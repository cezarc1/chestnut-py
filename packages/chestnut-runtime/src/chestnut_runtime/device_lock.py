import contextlib
import fcntl
import json
import math
import os
import sys
import time
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Self

from chestnut_runtime.errors import MemoryContextError

if TYPE_CHECKING:
    from types import TracebackType

    from chestnut_pci.usb import UsbDeviceInfo

_LOCK_DIR_ENV_VAR = "CHESTNUT_LOCK_DIR"
_LOCK_FILE_MODE = 0o600
_READ_CHUNK_BYTES = 4096
# How long opening the device waits for a holder that only takes a reading, and how often
# it looks again.
_TRANSIENT_WAIT_SECONDS = 1.0
_TRANSIENT_POLL_SECONDS = 0.01
_U32_MAX = 0xFFFF_FFFF


class LockState(StrEnum):
    FREE = "free"
    IN_USE = "in_use"
    DIRTY = "dirty"


@dataclass(frozen=True, slots=True)
class DeviceLockMetadata:
    pid: int
    cmdline: str
    started_at: float
    location: str
    dirty: bool
    saved_scratch_reg5: int = 0
    # True for a holder that opens the device for one reading and lets go, such as
    # ``chestnut-smi``. A job that finds one waits a moment instead of reporting it busy.
    transient: bool = False


@dataclass(frozen=True, slots=True)
class DeviceLockStatus:
    state: LockState
    device_id: str
    location: str
    lock_path: Path
    owner: DeviceLockMetadata | None = None


class DeviceBusyError(MemoryContextError):
    def __init__(
        self,
        device_id: str,
        location: str,
        lock_path: Path,
        owner: DeviceLockMetadata | None = None,
    ) -> None:
        self.device_id = device_id
        self.location = location
        self.lock_path = lock_path
        self.owner = owner
        if owner is not None:
            cmdline = owner.cmdline or "<unknown>"
            detail = f"held by pid {owner.pid} ({cmdline})"
        else:
            detail = "held by another process"
        msg = f"Chestnut device {device_id} at {location} is busy ({detail}); lockfile: {lock_path}"
        super().__init__(msg)


def default_device_lock_dir() -> Path:
    override = os.environ.get(_LOCK_DIR_ENV_VAR)
    if override is not None and override.strip():
        return Path(override).expanduser()
    return Path.home() / ".cache" / "chestnut" / "devices"


def _resolve_lock_dir(lock_dir: str | Path | None) -> Path:
    if lock_dir is None:
        return default_device_lock_dir()
    return Path(lock_dir).expanduser()


def _resolve_device_id(device_info: "UsbDeviceInfo") -> str:
    stable: object = getattr(device_info, "stable_id", None)
    if isinstance(stable, str) and stable:
        return stable
    return f"usb-{device_info.bus_number}-{device_info.device_address}"


def _is_plain_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _metadata_from_mapping(mapping: dict[object, object]) -> DeviceLockMetadata | None:
    pid = mapping.get("pid")
    cmdline = mapping.get("cmdline")
    started_at = mapping.get("started_at")
    location = mapping.get("location")
    dirty = mapping.get("dirty")
    saved_reg5 = mapping.get("saved_scratch_reg5", 0)
    transient = mapping.get("transient", False)
    valid = (
        _is_plain_int(pid)
        and isinstance(cmdline, str)
        and _is_finite_number(started_at)
        and isinstance(location, str)
        and isinstance(dirty, bool)
        and _is_plain_int(saved_reg5)
        and isinstance(saved_reg5, int)
        and 0 <= saved_reg5 <= _U32_MAX
        and isinstance(transient, bool)
    )
    if not valid:
        return None
    assert isinstance(pid, int)  # noqa: S101
    assert isinstance(cmdline, str)  # noqa: S101
    assert isinstance(started_at, (int, float))  # noqa: S101
    assert isinstance(location, str)  # noqa: S101
    assert isinstance(dirty, bool)  # noqa: S101
    assert isinstance(saved_reg5, int)  # noqa: S101
    assert isinstance(transient, bool)  # noqa: S101
    return DeviceLockMetadata(
        pid=pid,
        cmdline=cmdline,
        started_at=float(started_at),
        location=location,
        dirty=dirty,
        saved_scratch_reg5=saved_reg5,
        transient=transient,
    )


def _read_fd_bytes(fd: int) -> bytes:
    os.lseek(fd, 0, os.SEEK_SET)
    chunks: list[bytes] = []
    while True:
        chunk = os.read(fd, _READ_CHUNK_BYTES)
        if not chunk:
            break
        chunks.append(chunk)
    return b"".join(chunks)


def _parse_lock_payload(raw: bytes) -> tuple[DeviceLockMetadata | None, bool]:
    if not raw:
        return None, False
    try:
        parsed: object = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, True
    if not isinstance(parsed, dict):
        return None, True
    metadata = _metadata_from_mapping(parsed)
    if metadata is None:
        return None, True
    return metadata, False


def _read_lock_metadata(fd: int) -> tuple[DeviceLockMetadata | None, bool]:
    try:
        raw = _read_fd_bytes(fd)
    except OSError:
        return None, False
    return _parse_lock_payload(raw)


def _write_lock_metadata(fd: int, metadata: DeviceLockMetadata) -> None:
    payload = (
        json.dumps(
            {
                "cmdline": metadata.cmdline,
                "dirty": metadata.dirty,
                "location": metadata.location,
                "pid": metadata.pid,
                "saved_scratch_reg5": metadata.saved_scratch_reg5,
                "started_at": metadata.started_at,
                "transient": metadata.transient,
            },
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")
    os.lseek(fd, 0, os.SEEK_SET)
    os.ftruncate(fd, 0)
    with memoryview(payload) as view:
        written = 0
        while written < len(payload):
            written += os.write(fd, view[written:])


class DeviceLock:
    __slots__ = (
        "_fd",
        "_metadata",
        "device_id",
        "location",
        "lock_path",
        "previous_metadata",
        "was_dirty",
    )

    def __init__(  # noqa: PLR0913
        self,
        *,
        fd: int,
        device_id: str,
        location: str,
        lock_path: Path,
        metadata: DeviceLockMetadata,
        previous_metadata: DeviceLockMetadata | None,
        was_dirty: bool,
    ) -> None:
        self._fd: int | None = fd
        self._metadata = metadata
        self.device_id = device_id
        self.location = location
        self.lock_path = lock_path
        self.previous_metadata = previous_metadata
        self.was_dirty = was_dirty

    @property
    def metadata(self) -> DeviceLockMetadata:
        return self._metadata

    @property
    def released(self) -> bool:
        return self._fd is None

    @classmethod
    def acquire(
        cls,
        device_info: "UsbDeviceInfo",
        *,
        lock_dir: str | Path | None = None,
        transient: bool = False,
    ) -> Self:
        """Take the device's lock, or raise ``DeviceBusyError`` naming who has it.

        A process that works on the device is reported at once. A holder that is only
        taking a reading (``transient``), or someone only inspecting a lock nobody holds,
        is gone within a fraction of a second, so this waits for it, up to a second.
        """
        resolved_dir = _resolve_lock_dir(lock_dir)
        resolved_dir.mkdir(parents=True, exist_ok=True)
        device_id = _resolve_device_id(device_info)
        lock_path = resolved_dir / f"{device_id}.lock"
        open_flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
        fd = os.open(lock_path, open_flags, _LOCK_FILE_MODE)
        deadline = time.monotonic() + _TRANSIENT_WAIT_SECONDS
        try:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    owner, _ = _read_lock_metadata(fd)
                    # A process working on the device writes itself in as dirty.
                    working = owner is not None and owner.dirty and not owner.transient
                    if working or time.monotonic() >= deadline:
                        raise DeviceBusyError(
                            device_id=device_id,
                            location=device_info.location,
                            lock_path=lock_path,
                            owner=owner,
                        ) from None
                    time.sleep(_TRANSIENT_POLL_SECONDS)
        except BaseException:
            os.close(fd)
            raise

        try:
            prev, corrupt_nonempty = _read_lock_metadata(fd)
            was_dirty = bool((prev is not None and prev.dirty) or corrupt_nonempty)
            saved_reg5 = prev.saved_scratch_reg5 if (prev is not None and prev.dirty) else 0
            current = DeviceLockMetadata(
                pid=os.getpid(),
                cmdline=" ".join(sys.argv),
                started_at=time.time(),
                location=device_info.location,
                dirty=True,
                saved_scratch_reg5=saved_reg5,
                transient=transient,
            )
            _write_lock_metadata(fd, current)
        except BaseException:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                os.close(fd)
            raise

        return cls(
            fd=fd,
            device_id=device_id,
            location=device_info.location,
            lock_path=lock_path,
            metadata=current,
            previous_metadata=prev,
            was_dirty=was_dirty,
        )

    def update_saved_scratch_reg5(self, value: int) -> None:
        if not _is_plain_int(value):
            msg = f"saved_scratch_reg5 must be an int, got {type(value).__name__}"
            raise TypeError(msg)
        if not 0 <= value <= _U32_MAX:
            msg = f"saved_scratch_reg5 must fit in unsigned 32-bit int, got {value}"
            raise ValueError(msg)
        if self._fd is None:
            msg = f"Cannot update saved_scratch_reg5 on released lock for {self.device_id}"
            raise MemoryContextError(msg)
        updated = replace(self._metadata, saved_scratch_reg5=value)
        _write_lock_metadata(self._fd, updated)
        self._metadata = updated

    def release(self, *, clean: bool) -> None:
        # Never unlink the lockfile: flock binds to the open inode, so unlinking would allow a
        # racing acquirer to create and lock a second inode for the same device.
        fd = self._fd
        if fd is None:
            return
        self._fd = None
        updated = replace(
            self._metadata,
            dirty=not clean,
            saved_scratch_reg5=0 if clean else self._metadata.saved_scratch_reg5,
        )
        try:
            _write_lock_metadata(fd, updated)
            self._metadata = updated
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        _exc_val: BaseException | None,
        _exc_tb: "TracebackType | None",
    ) -> None:
        self.release(clean=exc_type is None)


def _read_lock_file(lock_path: Path) -> tuple[bool, DeviceLockMetadata | None, bool] | None:
    """Return (held, metadata, corrupt) for a lock file, or None when there is no file."""
    open_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(lock_path, open_flags)
    except FileNotFoundError:
        return None
    locked = False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            held = True
        else:
            locked = True
            held = False
        metadata, corrupt_nonempty = _read_lock_metadata(fd)
    finally:
        try:
            if locked:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
    return held, metadata, corrupt_nonempty


def read_lock_owner(lock_path: Path) -> DeviceLockMetadata | None:
    """Return the process holding this lock file right now, or None when nobody does."""
    found = _read_lock_file(lock_path)
    if found is None or not found[0]:
        return None
    return found[1]


def inspect_device_lock(
    device_info: "UsbDeviceInfo",
    *,
    lock_dir: str | Path | None = None,
) -> DeviceLockStatus:
    resolved_dir = _resolve_lock_dir(lock_dir)
    device_id = _resolve_device_id(device_info)
    lock_path = resolved_dir / f"{device_id}.lock"
    in_use, metadata, corrupt_nonempty = _read_lock_file(lock_path) or (False, None, False)
    if in_use:
        state = LockState.IN_USE
    elif (metadata is not None and metadata.dirty) or corrupt_nonempty:
        state = LockState.DIRTY
    else:
        state = LockState.FREE
    return DeviceLockStatus(
        state=state,
        device_id=device_id,
        location=device_info.location,
        lock_path=lock_path,
        owner=metadata,
    )


__all__ = [
    "DeviceBusyError",
    "DeviceLock",
    "DeviceLockMetadata",
    "DeviceLockStatus",
    "LockState",
    "default_device_lock_dir",
    "inspect_device_lock",
    "read_lock_owner",
]
