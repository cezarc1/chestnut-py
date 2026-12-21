"""The thread through which the process that owns the device answers ``chestnut-smi``.

Only the owner can read the device, so it reads on a viewer's behalf: a viewer touches the
request file beside the lock file, and this thread reads telemetry and writes the answer.
It does nothing but one ``stat`` a quarter of a second while nobody is asking.
"""

import contextlib
import threading
import time
import weakref
from collections.abc import Callable
from pathlib import Path

from chestnut_runtime.gpu_telemetry import DeviceTelemetry
from chestnut_runtime.smi_snapshot import (
    SmiSnapshot,
    SnapshotSource,
    pending_request,
    remove_telemetry_files,
    snapshot_from_telemetry,
    write_answer,
)

_INTERVAL_SECONDS = 0.25
_NS_PER_SECOND = 1_000_000_000


class TelemetryPublisher:
    """Answers telemetry requests for one open device until stopped.

    ``read`` is a method of the object that holds the device open.
    """

    def __init__(
        self, read: Callable[[], DeviceTelemetry], *, lock_path: Path, source: SnapshotSource
    ) -> None:
        # Weakly, so that this thread is never what keeps alive a device nobody closed.
        self._read = weakref.WeakMethod(read)
        self._lock_path = lock_path
        self._source = source
        self._served_ns: int | None = None
        self._stopped = threading.Event()
        # Held to write an answer and to remove the files, so no answer outlives a stop.
        self._files = threading.Lock()
        self._thread = threading.Thread(
            target=self._run, name="chestnut-telemetry-publisher", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        """Stop answering and remove the files. Does not wait for the thread.

        The caller may hold the lock a read in progress is waiting for, so joining here
        could never return. A read that finishes after this finds the publisher stopped
        and writes nothing.
        """
        self._stopped.set()
        # Never raises: close() calls this before it tears the device down.
        with self._files, contextlib.suppress(OSError):
            remove_telemetry_files(self._lock_path)

    def _run(self) -> None:
        while not self._stopped.wait(_INTERVAL_SECONDS):
            self.serve_once()

    def serve_once(self) -> bool:
        """Answer the pending request if there is a new one; return whether one was answered.

        Never raises: a sensor read for someone watching must not disturb the job.
        """
        read = self._read()
        if read is None:
            # The device was dropped without being closed: nothing is left to read.
            self._stopped.set()
            return False
        try:
            request_ns = pending_request(self._lock_path)
        except OSError:
            return False
        # A request older than this process was meant for an owner that is gone.
        if (
            request_ns is None
            or request_ns == self._served_ns
            or request_ns < int(self._source.started_at * _NS_PER_SECOND)
        ):
            return False
        try:
            snapshot = snapshot_from_telemetry(
                read(), source=self._source, taken_at=time.time(), request_ns=request_ns
            )
        except Exception as error:  # noqa: BLE001 - the viewer is told why instead
            snapshot = SmiSnapshot(
                taken_at=time.time(),
                source=self._source,
                request_ns=request_ns,
                error=f"{type(error).__name__}: {error}",
            )
        # Served whether or not the answer can be written, so that a full disk does not
        # turn one request into a device read on every tick.
        self._served_ns = request_ns
        with self._files:
            if self._stopped.is_set():
                return False
            try:
                write_answer(self._lock_path, snapshot)
            except OSError:
                # Nothing to tell and nobody to tell it to: the viewer reports no answer.
                return False
        return True


__all__ = ["TelemetryPublisher"]
