import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Self

from chestnut_pci.usb import discover_usb_devices
from chestnut_runtime import LockState, MemoryContext, inspect_device_lock, smi
from chestnut_runtime.smi_snapshot import SmiSnapshot, read_answer

_REPLAYS = 3000
_MIN_READINGS_MID_WORK = 2
_STEP_SECONDS = 60.0
# A job as a user would write one: it opens the device, captures a graph, replays it and
# prints a digest of the result. It waits for a line on stdin at each point where the test
# wants to look at it from outside.
_JOB = f"""
import hashlib, sys
import torch
from chestnut_py import register_device
from chestnut_runtime import MemoryContext

with MemoryContext.open() as context:
    register_device(context)
    print("ready", flush=True)
    sys.stdin.readline()
    start = torch.linspace(-1.0, 1.0, 4096)
    x, y = start.to("chestnut"), torch.zeros(4096, device="chestnut")
    graph = torch.accelerator.Graph()
    with graph:
        y.copy_(x).mul_(1.0001).add_(1.0)
        print("capturing", flush=True)
        sys.stdin.readline()
        x.copy_(y)
    for _ in range({_REPLAYS}):
        graph.replay()
    digest = hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()
    print("result", digest, context.stream_counters().graph_replays, flush=True)
    sys.stdin.readline()
    graph.reset()
    del x, y
print("closed", flush=True)
"""
_OPEN_AND_CLOSE = "from chestnut_runtime import MemoryContext; MemoryContext.open().close()"


class _Job:
    """A child process running ``_JOB``, driven one step at a time."""

    def __init__(self) -> None:
        self.process = subprocess.Popen(  # noqa: S603 - fixed local python -c probe
            [sys.executable, "-c", _JOB],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self._lines: queue.Queue[str] = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            self._lines.put(line.strip())

    def expect(self, word: str) -> list[str]:
        try:
            line = self._lines.get(timeout=_STEP_SECONDS)
        except queue.Empty:
            self.process.kill()
            _out, err = self.process.communicate()
            message = f"the job did not print {word!r}:\n{err}"
            raise AssertionError(message) from None
        assert line.split()[0] == word, line
        return line.split()[1:]

    def go(self) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write("\n")
        self.process.stdin.flush()

    def finish(self) -> None:
        self.go()
        self.expect("closed")
        assert self.process.wait(timeout=_STEP_SECONDS) == 0, self.process.stderr

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        if self.process.poll() is None:
            self.process.kill()
        self.process.communicate()


def _run_job_unwatched() -> list[str]:
    with _Job() as job:
        job.expect("ready")
        job.go()
        job.expect("capturing")
        job.go()
        result = job.expect("result")
        job.finish()
    return result


def _read() -> SmiSnapshot:
    snapshot = smi.read_snapshot(5.0)
    assert snapshot is not None
    return snapshot


def _smi(*arguments: str) -> "subprocess.CompletedProcess[str]":
    """Run the installed command, as a person or a script would."""
    script = Path(sys.executable).with_name("chestnut-smi")
    return subprocess.run(  # noqa: S603 - the installed command
        [str(script), *arguments],
        capture_output=True,
        text=True,
        check=False,
        timeout=_STEP_SECONDS,
    )


def _lock_state() -> LockState:
    return inspect_device_lock(discover_usb_devices()[0]).state


def _lock_path() -> Path:
    return inspect_device_lock(discover_usb_devices()[0]).lock_path


def _assert_plausible(snapshot: SmiSnapshot) -> None:
    assert snapshot.has_readings
    assert snapshot.error is None
    assert snapshot.name is not None
    assert snapshot.bus_id is not None
    assert snapshot.power_w is not None
    assert snapshot.power_limit_w is not None
    assert 0.0 < snapshot.power_w <= snapshot.power_limit_w
    assert snapshot.temperature_c is not None
    assert 0.0 < snapshot.temperature_c < 110.0
    assert snapshot.memory_total_bytes >= 1 << 30
    assert 0 <= snapshot.memory_used_bytes <= snapshot.memory_total_bytes


def test_a_free_device_is_read_directly_and_printed_like_nvidia_smi() -> None:
    snapshot = _read()

    _assert_plausible(snapshot)
    assert not snapshot.shared
    assert snapshot.memory_used_bytes == 0

    printed = _smi("--query-gpu=name,memory.total,power.draw", "--format=csv,noheader,nounits")
    assert printed.returncode == 0, printed.stderr
    name, total, power = printed.stdout.strip().split(", ")
    assert name == snapshot.name
    assert int(total) == snapshot.memory_total_bytes >> 20
    assert 0.0 < float(power) < 1000.0
    table = _smi().stdout
    assert {len(line) for line in table.splitlines()[1:] if line} == {91}
    assert "No running processes found" in table
    assert _lock_state() is LockState.FREE


def test_a_running_job_is_watched_without_changing_what_it_computes() -> None:
    unwatched = _run_job_unwatched()
    assert unwatched[1] == str(_REPLAYS)

    answers: list[SmiSnapshot] = []
    watching = threading.Event()

    def watch() -> None:
        while watching.is_set():
            answers.append(_read())
            time.sleep(0.05)

    with _Job() as job:
        job.expect("ready")
        idle = _read()
        assert idle.shared
        assert not idle.unanswered
        assert idle.source.pid == job.process.pid
        assert time.time() - idle.taken_at < 2.0
        _assert_plausible(idle)

        job.go()
        job.expect("capturing")
        # Reading telemetry would spoil the capture, so the job says so instead.
        during_capture = _read()
        assert during_capture.shared
        assert during_capture.error is not None
        assert "capturing a graph" in during_capture.error
        assert not during_capture.has_readings
        # A script asking for numbers now gets none, and a status that says so.
        asked = _smi("--query-gpu=power.draw,temperature.gpu", "--format=csv,noheader,nounits")
        assert (asked.returncode, asked.stdout) == (9, "")
        assert "capturing a graph" in asked.stderr

        watching.set()
        watcher = threading.Thread(target=watch)
        watcher.start()
        try:
            job.go()
            watched = job.expect("result")
        finally:
            watching.clear()
            watcher.join(timeout=_STEP_SECONDS)

        after = _read()
        _assert_plausible(after)
        assert after.memory_used_bytes > 0
        job.finish()

    # The capture survived being asked about, and every replay computed the same bits.
    assert watched == unwatched
    # Six on this desk. More than one, so the job really was read in the middle of its work.
    assert len(answers) >= _MIN_READINGS_MID_WORK
    assert all(answer.has_readings and not answer.unanswered for answer in answers)
    print(f"readings taken while the job replayed: {len(answers)}")  # noqa: T201 - the measurement is this test's output
    assert all(answer.shared and answer.source.pid == job.process.pid for answer in answers)
    assert _lock_state() is LockState.FREE
    assert read_answer(_lock_path()) is None
    assert not _read().shared


def test_a_killed_job_leaves_no_reading_that_is_shown_as_live() -> None:
    with _Job() as job:
        job.expect("ready")
        assert _read().source.pid == job.process.pid
        job.process.send_signal(signal.SIGKILL)
        job.process.wait(timeout=_STEP_SECONDS)

    # The job could not clean up: its answer is still there, and must not be believed.
    left_behind = read_answer(_lock_path())
    assert left_behind is not None
    assert left_behind.source.pid == job.process.pid
    assert _lock_state() is LockState.DIRTY

    snapshot = _read()

    assert not snapshot.shared
    _assert_plausible(snapshot)
    assert _lock_state() is LockState.FREE
    with MemoryContext.open() as context:
        va = context.allocate(4096)
        context.write_va(va, bytes(range(256)))
        assert context.read_va(va, 256) == bytes(range(256))
        context.free(va)


def test_jobs_start_while_the_device_is_read_in_a_tight_loop() -> None:
    # Each direct read holds the device for a moment. A job must wait that moment out
    # instead of being told the device is busy.
    reads: list[bool] = []
    failures: list[BaseException] = []
    watching = threading.Event()
    watching.set()

    def watch() -> None:
        while watching.is_set():
            try:
                reads.append(_read().shared)
            except BaseException as error:  # noqa: BLE001 - reported by the test below
                failures.append(error)
                return

    watcher = threading.Thread(target=watch)
    watcher.start()
    try:
        deadline = time.monotonic() + 5.0
        while not reads and time.monotonic() < deadline:
            time.sleep(0.01)
        jobs = [
            subprocess.run(  # noqa: S603 - fixed local python -c probe
                [sys.executable, "-c", _OPEN_AND_CLOSE],
                capture_output=True,
                text=True,
                check=False,
                timeout=_STEP_SECONDS,
            )
            for _ in range(5)
        ]
    finally:
        watching.clear()
        watcher.join(timeout=_STEP_SECONDS)

    assert [job.returncode for job in jobs] == [0] * 5, [job.stderr for job in jobs]
    assert failures == []
    # Both kinds of read happened: straight from the device, and through a job.
    assert False in reads
    print(f"reads while jobs started: {len(reads)}, through a job: {sum(reads)}")  # noqa: T201 - the measurement is this test's output
    assert _lock_state() is LockState.FREE
