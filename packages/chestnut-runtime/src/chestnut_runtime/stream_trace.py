import contextlib
import json
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from chestnut_runtime.amd_wmma import GPU_CLOCK_TICKS_PER_MICROSECOND

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping
    from pathlib import Path

_LABEL: ContextVar[str | None] = ContextVar("chestnut_launch_label", default=None)
_HOST_TRACK = 0
_GPU_TRACK = 1


@contextlib.contextmanager
def launch_label(label: str) -> "Generator[None]":
    token = _LABEL.set(label)
    try:
        yield
    finally:
        _LABEL.reset(token)


def current_label() -> str | None:
    return _LABEL.get()


@dataclass(frozen=True, slots=True)
class LaunchRecord:
    timeline_value: int
    label: str
    kernel: str
    sizes: tuple[int, ...]
    batch_id: int
    host_submit_ns: int
    gpu_start_ticks: int | None = None
    gpu_end_ticks: int | None = None


class StreamTrace:
    def __init__(self) -> None:
        self._records: list[LaunchRecord] = []
        self._unresolved: dict[int, int] = {}

    def append(self, record: LaunchRecord) -> None:
        if record.gpu_start_ticks is None:
            self._unresolved[record.timeline_value] = len(self._records)
        self._records.append(record)

    def unresolved_values(self) -> tuple[int, ...]:
        return tuple(self._unresolved)

    def resolve(self, ticks: "Mapping[int, tuple[int, int]]") -> None:
        for value, (start, end) in ticks.items():
            index = self._unresolved.pop(value, None)
            if index is not None:
                self._records[index] = replace(
                    self._records[index], gpu_start_ticks=start, gpu_end_ticks=end
                )

    def records(self) -> tuple[LaunchRecord, ...]:
        return tuple(self._records)

    def to_chrome_trace(self, path: "Path") -> None:
        events: list[dict[str, object]] = [
            {"ph": "M", "name": "thread_name", "pid": 0, "tid": tid, "args": {"name": name}}
            for tid, name in ((_HOST_TRACK, "host submit"), (_GPU_TRACK, "gpu execute"))
        ]
        host_origin = min((record.host_submit_ns for record in self._records), default=0)
        gpu_origin = min(
            (r.gpu_start_ticks for r in self._records if r.gpu_start_ticks is not None),
            default=0,
        )
        for record in self._records:
            args = {
                "timeline_value": record.timeline_value,
                "kernel": record.kernel,
                "sizes": list(record.sizes),
                "batch": record.batch_id,
            }
            events.append(
                {
                    "ph": "i",
                    "name": record.label,
                    "pid": 0,
                    "tid": _HOST_TRACK,
                    "ts": (record.host_submit_ns - host_origin) / 1_000,
                    "s": "t",
                    "args": args,
                }
            )
            if record.gpu_start_ticks is not None and record.gpu_end_ticks is not None:
                events.append(
                    {
                        "ph": "X",
                        "name": record.label,
                        "pid": 0,
                        "tid": _GPU_TRACK,
                        "ts": (record.gpu_start_ticks - gpu_origin)
                        / GPU_CLOCK_TICKS_PER_MICROSECOND,
                        "dur": (record.gpu_end_ticks - record.gpu_start_ticks)
                        / GPU_CLOCK_TICKS_PER_MICROSECOND,
                        "args": args,
                    }
                )
        path.write_text(json.dumps({"traceEvents": events}, indent=1) + "\n")


@dataclass(frozen=True, slots=True)
class StreamFaultSnapshot:
    last_completed_value: int
    pending_launch: LaunchRecord | None
    ring_read_pointer: int | None
    ring_write_pointer: int


@dataclass(frozen=True, slots=True)
class AmdStreamFaultReport:
    snapshot: StreamFaultSnapshot
    cp_status: int | None
    gc_fault_status: int | None
