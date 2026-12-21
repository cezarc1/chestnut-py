import errno
import gc
import os
import threading
import time
from pathlib import Path

import pytest

from chestnut_runtime import telemetry_publisher
from chestnut_runtime.gpu_telemetry import DeviceTelemetry
from chestnut_runtime.smi_snapshot import (
    SnapshotSource,
    pending_request,
    read_answer,
    telemetry_answer_path,
    telemetry_request_path,
    touch_request,
)
from chestnut_runtime.telemetry_publisher import TelemetryPublisher
from tests.unit.runtime.telemetry_samples import sample_device

STARTED_AT = 1_000.0
SOURCE = SnapshotSource(pid=4242, started_at=STARTED_AT, cmdline="python train.py")


class _Device:
    def __init__(self) -> None:
        self.reads = 0
        self.error: Exception | None = None

    def read(self) -> DeviceTelemetry:
        self.reads += 1
        if self.error is not None:
            raise self.error
        return sample_device()


def _publisher(tmp_path: Path, device: _Device) -> TelemetryPublisher:
    return TelemetryPublisher(device.read, lock_path=tmp_path / "dock.lock", source=SOURCE)


@pytest.fixture
def quick_ticks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let a started thread look for requests a hundred times a second."""
    monkeypatch.setattr(telemetry_publisher, "_INTERVAL_SECONDS", 0.01)


def _ended(publisher: TelemetryPublisher) -> bool:
    publisher._thread.join(5.0)
    return not publisher._thread.is_alive()


def _request(tmp_path: Path) -> int:
    return touch_request(tmp_path / "dock.lock")


def test_a_request_is_answered_once(tmp_path: Path) -> None:
    device = _Device()
    publisher = _publisher(tmp_path, device)
    assert not publisher.serve_once()

    request = _request(tmp_path)

    assert publisher.serve_once()
    assert not publisher.serve_once()
    answer = read_answer(tmp_path / "dock.lock")
    assert answer is not None
    assert (answer.source, answer.request_ns, answer.error) == (SOURCE, request, None)
    assert answer.has_readings
    assert time.time() - answer.taken_at < 5.0
    assert device.reads == 1


def test_each_new_request_gets_a_new_reading(tmp_path: Path) -> None:
    device = _Device()
    publisher = _publisher(tmp_path, device)
    _request(tmp_path)
    publisher.serve_once()

    request = telemetry_request_path(tmp_path / "dock.lock")
    later = request.stat().st_mtime_ns + 1_000_000
    os.utime(request, ns=(later, later))

    assert publisher.serve_once()
    answer = read_answer(tmp_path / "dock.lock")
    assert answer is not None
    assert answer.request_ns == later
    assert device.reads == 2


def test_a_request_left_from_before_this_owner_started_is_ignored(tmp_path: Path) -> None:
    device = _Device()
    publisher = _publisher(tmp_path, device)
    _request(tmp_path)
    before = int((STARTED_AT - 1.0) * 1e9)
    os.utime(telemetry_request_path(tmp_path / "dock.lock"), ns=(before, before))

    assert not publisher.serve_once()
    assert device.reads == 0
    assert read_answer(tmp_path / "dock.lock") is None


def test_a_failed_read_is_answered_with_the_reason_and_the_next_one_is_tried(
    tmp_path: Path,
) -> None:
    device = _Device()
    device.error = RuntimeError("capturing a graph")
    publisher = _publisher(tmp_path, device)
    request = _request(tmp_path)

    assert publisher.serve_once()

    failed = read_answer(tmp_path / "dock.lock")
    assert failed is not None
    assert failed.error == "RuntimeError: capturing a graph"
    assert (failed.request_ns, failed.has_readings) == (request, False)

    device.error = None
    later = request + 1_000_000
    os.utime(telemetry_request_path(tmp_path / "dock.lock"), ns=(later, later))

    assert publisher.serve_once()
    recovered = read_answer(tmp_path / "dock.lock")
    assert recovered is not None
    assert (recovered.error, recovered.has_readings) == (None, True)


def test_a_lock_directory_that_went_away_does_not_raise_into_the_job(tmp_path: Path) -> None:
    device = _Device()
    publisher = TelemetryPublisher(
        device.read, lock_path=tmp_path / "gone" / "dock.lock", source=SOURCE
    )

    assert not publisher.serve_once()


def test_an_answer_that_cannot_be_written_does_not_raise_into_the_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = _Device()
    publisher = _publisher(tmp_path, device)
    _request(tmp_path)

    def refuse(*_args: object) -> None:
        raise OSError(errno.ENOSPC, "disk full")

    monkeypatch.setattr("chestnut_runtime.telemetry_publisher.write_answer", refuse)

    assert not publisher.serve_once()
    assert device.reads == 1
    # A full disk must not turn one request into a device read every tick.
    assert not publisher.serve_once()
    assert device.reads == 1


def test_stopping_removes_the_files_and_nothing_is_written_afterwards(tmp_path: Path) -> None:
    device = _Device()
    publisher = _publisher(tmp_path, device)
    _request(tmp_path)
    publisher.serve_once()

    publisher.stop()

    assert list(tmp_path.iterdir()) == []
    _request(tmp_path)
    assert not publisher.serve_once()
    assert not telemetry_answer_path(tmp_path / "dock.lock").exists()


@pytest.mark.usefixtures("quick_ticks")
def test_the_thread_answers_while_it_runs_and_ends_when_stopped(tmp_path: Path) -> None:
    device = _Device()
    publisher = _publisher(tmp_path, device)
    before = threading.active_count()

    publisher.start()
    try:
        request = _request(tmp_path)
        # touch_request creates the file, then sets its time: a tick between the two answers
        # the creation time first. As chestnut-smi does, wait for an answer to this request.
        # The deadline only bounds a thread that never answers; it is not a speed check.
        deadline = time.monotonic() + 60.0
        answer = None
        while time.monotonic() < deadline:
            answer = read_answer(tmp_path / "dock.lock")
            if answer is not None and (answer.request_ns or 0) >= request:
                break
            time.sleep(0.005)
        assert answer is not None
        assert answer.request_ns == request
    finally:
        publisher.stop()

    assert _ended(publisher)
    assert threading.active_count() == before
    assert pending_request(tmp_path / "dock.lock") is None


class _StuckDevice:
    def __init__(self) -> None:
        self.reading = threading.Event()
        self.release = threading.Event()

    def read(self) -> DeviceTelemetry:
        self.reading.set()
        self.release.wait(10.0)
        return sample_device()


@pytest.mark.usefixtures("quick_ticks")
def test_stopping_does_not_wait_for_a_read_that_is_stuck(tmp_path: Path) -> None:
    # The job closes the device while holding the lock a read waits on, so stopping
    # must never join the thread.
    device = _StuckDevice()
    publisher = TelemetryPublisher(device.read, lock_path=tmp_path / "dock.lock", source=SOURCE)
    publisher.start()
    _request(tmp_path)
    assert device.reading.wait(5.0)

    started = time.monotonic()
    publisher.stop()
    stop_seconds = time.monotonic() - started
    device.release.set()

    assert stop_seconds < 1.0
    assert _ended(publisher)
    # The read finished after the stop, and its answer was not written.
    assert not telemetry_answer_path(tmp_path / "dock.lock").exists()


@pytest.mark.usefixtures("quick_ticks")
def test_the_thread_ends_when_the_device_it_reads_was_dropped_unclosed(tmp_path: Path) -> None:
    # The thread must not be what keeps the device's owner alive, and has nothing to
    # read once that owner is gone.
    device = _Device()
    publisher = _publisher(tmp_path, device)
    publisher.start()
    request = _request(tmp_path)

    del device
    gc.collect()

    assert _ended(publisher)
    assert pending_request(tmp_path / "dock.lock") == request
    assert not publisher.serve_once()


def test_stopping_never_raises_when_a_file_cannot_be_removed(tmp_path: Path) -> None:
    # close() calls this before it tears the device down; an error here would skip all of it.
    publisher = _publisher(tmp_path, _Device())
    telemetry_request_path(tmp_path / "dock.lock").mkdir()

    publisher.stop()

    assert not publisher.serve_once()
