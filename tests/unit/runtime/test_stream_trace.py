import json
from typing import TYPE_CHECKING

from chestnut_runtime.stream_trace import LaunchRecord, StreamTrace, current_label, launch_label

if TYPE_CHECKING:
    from pathlib import Path


def _record(value: int, *, start: int | None = 100, end: int | None = 300) -> LaunchRecord:
    return LaunchRecord(
        timeline_value=value,
        label="aten.add.Tensor",
        kernel="ADD",
        sizes=(4, 4),
        batch_id=1,
        host_submit_ns=1_000 * value,
        gpu_start_ticks=start,
        gpu_end_ticks=end,
    )


def test_launch_label_nests_and_restores() -> None:
    assert current_label() is None
    with launch_label("aten.add.Tensor"):
        assert current_label() == "aten.add.Tensor"
        with launch_label("aten.mul.Tensor"):
            assert current_label() == "aten.mul.Tensor"
        assert current_label() == "aten.add.Tensor"
    assert current_label() is None


def test_trace_resolves_gpu_times_by_timeline_value() -> None:
    trace = StreamTrace()
    trace.append(_record(1, start=None, end=None))
    trace.append(_record(2, start=None, end=None))
    trace.resolve({1: (10, 20)})
    first, second = trace.records()
    assert (first.gpu_start_ticks, first.gpu_end_ticks) == (10, 20)
    assert second.gpu_start_ticks is None
    assert trace.unresolved_values() == (2,)


def test_chrome_trace_export_is_valid_json_with_two_tracks(tmp_path: "Path") -> None:
    trace = StreamTrace()
    trace.append(_record(1))
    path = tmp_path / "trace.json"
    trace.to_chrome_trace(path)

    events = json.loads(path.read_text())["traceEvents"]
    tracks = {event["args"]["name"] for event in events if event["ph"] == "M"}
    assert tracks == {"host submit", "gpu execute"}
    gpu = next(event for event in events if event["ph"] == "X" and event["tid"] == 1)
    assert gpu["name"] == "aten.add.Tensor"
    assert gpu["dur"] == 2.0
    assert gpu["args"]["timeline_value"] == 1
