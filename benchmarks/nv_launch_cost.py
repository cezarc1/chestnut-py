"""What kernel launches cost on the RTX 4090 in the dock, phase by phase (device-exclusive).

``uv run python benchmarks/nv_launch_cost.py [--launches N] [--batch B] [--kernel NAME]
[--json PATH]``

One ``NvContext``, one 4,096-byte buffer, three passes. A pass is timed by the flush: a launch
alone is a flush of one. Pass "context": N launches through the public ``NvContext.launch``
(``enqueue`` then ``flush``), which checks the card's health at most once a second. Pass
"floor": one health check, then N launches straight through the queue the context holds
(``NvQueue.enqueue`` then ``NvQueue.flush``): the cost without the context's own lines and
check. Pass "queued": N // B flushes of B launches each through ``NvContext.enqueue`` and
``NvContext.flush``, each flush timed with its B enqueues (B is at most 64, ``nv_queue.MOST``).
After each pass the buffer (first filled with 0xFF) is read back and every word compared; a
wrong word is an error exit. Each pass's first flush is reported apart (the context pass's
compiles or reads the cached kernel, allocates its local memory, uploads it and maps the launch
block region; the queued pass's grows the region to B launches).

To split a flush without changing the runtime, these are wrapped on the live objects for the
run and put back in ``finally`` (the instance attributes deleted, the module name reassigned):
``refuse_launch``, ``load``, ``pack``, ``check``, ``semaphore``, ``poke``, ``stage``, ``run``
and ``wait`` on ``gpu._compute`` (the ``NvLauncher``); ``enqueue`` and ``flush`` on
``gpu._queue``; ``upload_checked`` on ``gpu._transfer`` (the launch blocks by the ring);
``nv_compute.drain_status_queue`` (called in ``wait``); and the dock session's public transfer
methods (``SESSION_METHODS``) on ``gpu._session``. Reaching private names is acceptable in a
measurement script: nothing wrapped changes what it does, and everything is restored however
the run ends. A phase's time is its own: a phase entered inside another (``pack`` inside
``enqueue``; ``semaphore``, ``poke``, ``upload_checked``, ``stage``, ``run`` and ``wait`` inside
``flush``; ``drain_status_queue`` inside ``wait``) is taken out of the outer one, so the phases
plus "other" (``NvContext``'s own lines and the wrappers) are the whole flush. A session call
made inside another (``pcie_mem_read`` calling ``pcie_mem_read_into``, the interrupt's poke
inside ``sram_read_released_by``) is counted once, as the outer call.
"""

import argparse
import json
import runpy
import statistics
import struct
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from chestnut_runtime import nv_compute
from chestnut_runtime.nv_context import NvContext
from chestnut_runtime.nv_queue import MOST

WORDS, BLOCK = 1024, 256  # 4,096 bytes; fill_affine's and xfer_pattern_fill's block
COMPUTE_PHASES = ("refuse_launch", "check", "load", "pack", "semaphore", "poke", "stage", "run")
COMPUTE_PHASES += ("wait",)
QUEUE_PHASES = ("enqueue", "flush")
TRANSFER_PHASES = ("upload_checked",)
PHASES = (*QUEUE_PHASES, *COMPUTE_PHASES, *TRANSFER_PHASES)
_DRAIN = "drain_status_queue"
SESSION_METHODS = (
    *("pcie_peek_u32", "pcie_poke_u32", "pcie_mem_read", "pcie_mem_read_into", "pcie_mem_write"),
    *("sram_read", "sram_write", "sram_arm", "sram_fill", "sram_read_released_by"),
    *("sram_stream_write", "sram_stream_read_into", "xdata_read", "xdata_write"),
    *("pci_config_read", "pci_config_write", "pcie_settle", "pcie_mem_read32_or_silence"),
)
_SEED = 1


def _mix32(x: int) -> int:  # xfer_pattern.cuh's lowbias32
    x = (x ^ x >> 16) * 0x7FEB352D & 0xFFFFFFFF
    x = (x ^ x >> 15) * 0x846CA68B & 0xFFFFFFFF
    return x ^ x >> 16


# Only a kernel whose every output word is known is measured, so the numbers are of launches
# that worked. Each: its arguments after the buffer, and what word i must read.
CHECKED: Mapping[str, tuple[tuple[int, ...], Callable[[int], int]]] = {
    "fill_affine": ((WORDS,), lambda i: i * 3 + 7),
    "xfer_pattern_fill": ((WORDS, _SEED, 0), lambda i: _mix32(i ^ _mix32(_SEED ^ 0x9E3779B9))),
}


class WrongOutputError(RuntimeError):
    """The kernel's output, read back, is not what it must write."""


@dataclass(frozen=True, slots=True)
class Flush:
    """One timed flush, with the enqueues before it in its pass."""

    total_s: float
    phases_s: Mapping[str, float]  # each phase's own seconds, "other" included: sums to total
    usb_s: Mapping[str, float]  # session seconds within each phase's own time
    entered: Mapping[str, int]
    usb_calls: Mapping[str, tuple[float, ...]]  # each outer session call's seconds, by name


@dataclass(frozen=True, slots=True)
class Pass:
    name: str
    flushes: tuple[Flush, ...]
    per_flush: int  # launches in each flush
    before: Flush | None = None  # the floor's one health check


@dataclass(frozen=True, slots=True)
class Measurement:
    kernel: str
    passes: tuple[Pass, Pass, Pass]
    temperature_c: tuple[float | None, float | None]


class _Recorder:
    """Time phases and session calls while ``active``; otherwise pass straight on."""

    def __init__(self) -> None:
        self.active, self.usb_depth = False, 0
        self.stack: list[str] = []
        self.inside: list[float] = []  # seconds spent in phases entered inside each on the stack
        self.phases: defaultdict[str, float] = defaultdict(float)
        self.usb: defaultdict[str, float] = defaultdict(float)
        self.entered: defaultdict[str, int] = defaultdict(int)
        self.calls: defaultdict[str, list[float]] = defaultdict(list)

    def phase(self, name: str, inner: Callable[..., Any]) -> Callable[..., Any]:
        def timed(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - any wrapped method
            if not self.active:
                return inner(*args, **kwargs)
            self.entered[name] += 1
            self.stack.append(name)
            self.inside.append(0.0)
            began = time.perf_counter()
            try:
                return inner(*args, **kwargs)
            finally:
                took = time.perf_counter() - began
                self.stack.pop()
                self.phases[name] += took - self.inside.pop()
                if self.inside:
                    self.inside[-1] += took

        return timed

    def session(self, name: str, inner: Callable[..., Any]) -> Callable[..., Any]:
        def timed(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - any session method
            if not self.active or self.usb_depth:
                return inner(*args, **kwargs)
            self.usb_depth += 1
            began = time.perf_counter()
            try:
                return inner(*args, **kwargs)
            finally:
                took = time.perf_counter() - began
                self.usb_depth -= 1
                self.calls[name].append(took)
                self.usb[self.stack[-1] if self.stack else "other"] += took

        return timed

    def timed(self, work: Callable[[], object]) -> Flush:
        for kept in (self.phases, self.usb, self.entered, self.calls):
            kept.clear()
        self.active, began = True, time.perf_counter()
        try:
            work()
        finally:
            total, self.active = time.perf_counter() - began, False
        phases = {**self.phases, "other": total - sum(self.phases.values())}
        calls = {name: tuple(each) for name, each in self.calls.items()}
        return Flush(total, phases, dict(self.usb), dict(self.entered), calls)


_Undo = list[tuple[object, str, object]]


def _wrap(gpu: NvContext, recorder: _Recorder) -> _Undo:
    """Wrap the phases and session calls on ``gpu``'s live objects; return how to put them back."""
    undo: _Undo = []
    for target, names, wrap in (
        (gpu._compute, COMPUTE_PHASES, recorder.phase),  # noqa: SLF001 - what a flush runs on
        (gpu._queue, QUEUE_PHASES, recorder.phase),  # noqa: SLF001
        (gpu._transfer, TRANSFER_PHASES, recorder.phase),  # noqa: SLF001 - large flushes' blocks
        (gpu._session, SESSION_METHODS, recorder.session),  # noqa: SLF001
    ):
        for name in (n for n in names if hasattr(target, n)):
            undo.append((target, name, vars(target).get(name)))
            setattr(target, name, wrap(name, getattr(target, name)))
    return undo


def measure(gpu: NvContext, kernel: str, launches: int, batch: int) -> Measurement:
    """Run the three passes on ``gpu`` with the wrappers in place; put them back however it ends."""
    queue = gpu._queue  # noqa: SLF001 - the floor's launches go straight through it
    tail, word = CHECKED[kernel]
    recorder = _Recorder()
    undo = _wrap(gpu, recorder)
    drain = nv_compute.drain_status_queue
    setattr(nv_compute, _DRAIN, recorder.phase(_DRAIN, drain))
    try:
        out = gpu.allocate(WORDS * 4)
        args, grid, block = [out, *tail], (-(-WORDS // BLOCK), 1, 1), (BLOCK, 1, 1)
        before = _temperature(gpu)

        def run(
            name: str,
            flush: Callable[[], None],
            flushes: int,
            per_flush: int,
            check: Flush | None = None,
        ) -> Pass:
            gpu.write_va(out, b"\xff" * (WORDS * 4))  # no word left from the last pass
            timed = tuple(recorder.timed(flush) for _ in range(flushes))
            got = struct.unpack(f"<{WORDS}I", gpu.read_va(out, WORDS * 4))
            for i, value in enumerate(got):
                if value != word(i) & 0xFFFFFFFF:
                    msg = f"{kernel}, {name} pass: word {i}: 0x{value:X}, not 0x{word(i):X}"
                    raise WrongOutputError(msg)
            return Pass(name, timed, per_flush, check)

        def direct() -> None:
            with gpu._guarded():  # noqa: SLF001 - a held dock read is reported as the context does
                queue.enqueue(kernel, args, grid=grid, block=block)
                queue.flush()

        def queued() -> None:
            for _ in range(batch):
                gpu.enqueue(kernel, args, grid=grid, block=block)
            gpu.flush()

        first = run(
            "context", lambda: gpu.launch(kernel, args, grid=grid, block=block), launches, 1
        )
        check = recorder.timed(gpu._check)  # noqa: SLF001 - the floor's own health check
        floor = run("floor", direct, launches, 1, check)
        many = run("queued", queued, launches // batch, batch)
        return Measurement(kernel, (first, floor, many), (before, _temperature(gpu)))
    finally:
        setattr(nv_compute, _DRAIN, drain)
        for target, name, own in reversed(undo):
            if own is None:
                delattr(target, name)
            else:
                setattr(target, name, own)


def _temperature(gpu: NvContext) -> float | None:
    reading = gpu.read_telemetry().gpu  # one 512 KB read of the dock, as a health check's
    return None if reading is None else reading.temperature_c


def _ms(seconds: Sequence[float]) -> float:
    return round(statistics.median(seconds) * 1e3, 4)


def _pass_summary(one: Pass) -> dict[str, Any]:
    steady = one.flushes[1:]  # the first is reported apart
    totals = [x.total_s for x in steady]
    deciles = statistics.quantiles(totals, n=10, method="inclusive")
    per_launch = statistics.median(totals) / one.per_flush
    order = (*PHASES, _DRAIN, "other")
    phases = sorted({n for x in steady for n in x.phases_s}, key=order.index)
    names = {n for x in steady for n in x.usb_calls}
    calls = {n: [c for x in steady for c in x.usb_calls.get(n, ())] for n in names}
    return {
        "name": one.name,
        "flushes": len(one.flushes),
        "launches_per_flush": one.per_flush,
        "first_ms": round(one.flushes[0].total_s * 1e3, 4),
        "median_ms": _ms(totals),
        "p10_ms": round(deciles[0] * 1e3, 4),
        "p90_ms": round(deciles[8] * 1e3, 4),
        "launch_ms": round(per_launch * 1e3, 4),
        "launches_per_s": round(1 / per_launch, 1),
        "s_for_1500": round(1500 * per_launch, 3),
        "check_before_ms": None if one.before is None else _ms([one.before.total_s]),
        "phases": {
            n: {
                "median_ms": _ms([x.phases_s.get(n, 0.0) for x in steady]),
                "share": round(sum(x.phases_s.get(n, 0.0) for x in steady) / sum(totals), 4),
                "usb_median_ms": _ms([x.usb_s.get(n, 0.0) for x in steady]),
            }
            for n in phases
        },
        "usb": {
            n: {"calls_per_flush": len(c) / len(steady), "median_ms": _ms(c)}
            for n, c in sorted(calls.items())
        },
        "raw": {
            "total_ms": [x.total_s * 1e3 for x in one.flushes],
            "phases_ms": [{n: s * 1e3 for n, s in x.phases_s.items()} for x in one.flushes],
        },
    }


def summary(measured: Measurement) -> dict[str, Any]:
    """Return the table's numbers and each launch's raw times; percentiles leave out the first."""
    passes = [_pass_summary(one) for one in measured.passes]
    return {"kernel": measured.kernel, "temperature_c": measured.temperature_c, "passes": passes}


def table(measured: Measurement) -> str:
    """Return the numbers as a table narrow enough for a phone."""
    record = summary(measured)
    passes, (hot, cool) = record["passes"], measured.temperature_c
    context, floor, queued = passes
    lines = [f"{measured.kernel}, {queued['launches_per_flush']} a queued flush; {hot} -> {cool} C"]
    lines.append(f"{'':20}" + "".join(f"{one['name']:>9}" for one in passes))
    for key, label in (
        *(("flushes", "flushes"), ("first_ms", "first ms"), ("median_ms", "flush ms")),
        *(("p10_ms", "p10 ms"), ("p90_ms", "p90 ms"), ("launch_ms", "launch ms")),
        # about one nanoGPT training step's launches (1,474 on the laptop model)
        *(("launches_per_s", "launches/s"), ("s_for_1500", "s for 1,500 launches")),
    ):
        lines.append(f"{label:20}" + "".join(f"{one[key]:>9}" for one in passes))
    lines.append(f"the floor's one health check: {floor['check_before_ms']} ms")
    for one in (context, floor, queued):
        lines += ["", f"{one['name'] + ': phase':20}{'ms':>9}{'share':>7}{'usb ms':>8}"]
        for name, it in one["phases"].items():
            ms, usb = it["median_ms"], it["usb_median_ms"]
            lines.append(f"{name:20}{ms:>9.3f}{it['share']:>7.0%}{usb:>8.3f}")
        lines += ["", f"{one['name'] + ': usb call':24}{'/flush':>7}{'ms/call':>9}"]
        for name, it in one["usb"].items():
            lines.append(f"{name:24}{it['calls_per_flush']:>7.2f}{it['median_ms']:>9.3f}")
    return "\n".join(lines)


def write_json(measured: Measurement, path: Path) -> None:
    """Write the numbers; ``_records.without_serials`` blanks any serial a later field adds."""
    records = runpy.run_path(str(Path(__file__).resolve().parent / "_records.py"))
    path.write_text(json.dumps(records["without_serials"](summary(measured)), indent=2) + "\n")


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--launches", type=int, default=200, help="in each pass, 3 or more")
    parser.add_argument(
        "--batch", type=int, default=MOST, help=f"launches a queued flush, 1 to {MOST}"
    )
    parser.add_argument("--kernel", default="fill_affine", choices=sorted(CHECKED))
    parser.add_argument("--json", type=Path, default=None, help="also write the numbers here")
    arguments = parser.parse_args(argv)
    if not 1 <= arguments.batch <= MOST:
        parser.error(f"--batch: a flush holds 1 to {MOST} launches")
    if arguments.launches < 3 * arguments.batch:
        # the first flush of each pass apart, two more for the deciles
        parser.error("--launches: the queued pass needs 3 flushes; give 3 * --batch or more")
    return arguments


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(sys.argv[1:] if argv is None else argv)
    with NvContext.open() as gpu:  # reset and the lock released however this ends, Ctrl-C too
        measured = measure(gpu, arguments.kernel, arguments.launches, arguments.batch)
    print(table(measured))
    if arguments.json is not None:
        write_json(measured, arguments.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
