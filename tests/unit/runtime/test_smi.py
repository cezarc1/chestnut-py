import dataclasses
import re
from collections.abc import Callable
from pathlib import Path
from typing import Self

import pytest

from chestnut_pci import PciIdentity
from chestnut_pci.errors import LibUsbError
from chestnut_pci.pci import PciBdf
from chestnut_pci.telemetry import ChestnutDockTelemetry, SlotState
from chestnut_runtime import _cli, smi
from chestnut_runtime._version import __version__
from chestnut_runtime.gpu_telemetry import (
    DeviceTelemetry,
    FindingSeverity,
    GpuTelemetry,
    assess_telemetry,
)
from chestnut_runtime.nv_card import NvBootError, NvBootStage
from chestnut_runtime.nv_telemetry import nv_gpu_telemetry
from chestnut_runtime.nv_telemetry_page import decode_shared_data
from chestnut_runtime.smi_snapshot import (
    SmiSnapshot,
    SnapshotSource,
    nvidia_firmware_failed,
    nvidia_firmware_starting,
    nvidia_snapshot,
    snapshot_from_telemetry,
)
from tests.unit.runtime.telemetry_samples import (
    COMPLETION_TIMEOUT,
    GOLDEN,
    RIG_SLOT,
    SERIAL_CANARY,
    sample_aer,
    sample_device,
    sample_dock,
    serial_canary_leaks,
    with_serial_canary,
)
from tests.unit.runtime.test_nv_telemetry import idle_page

NVIDIA = (GOLDEN / "nvidia_smi_580_default.txt").read_text().splitlines()
# Every field --query-gpu accepts: the ones filled in, then the rest of nvidia-smi's.
GPU_FIELD_NAMES = tuple(field.name for field in smi._GPU_FIELDS)
WIDTH = 91
# Local time is not pinned, so timestamps are checked by shape.
NOW = 1_800_000_100.0
VIEWER = SnapshotSource(pid=99, started_at=NOW, cmdline="chestnut-smi")
JOB = SnapshotSource(pid=51234, started_at=NOW - 600.0, cmdline="python train.py --steps 9000")
# What a script written against nvidia-smi pulls out of the readings row.
READINGS_ROW = re.compile(
    r"^\|\s*(?P<fan>\d+)%\s+(?P<temp>\d+)C\s+(?P<perf>\S+)\s+(?P<power>\d+)W\s*/\s*"
    r"(?P<cap>\d+)W\s*\|\s*(?P<used>\d+)MiB\s*/\s*(?P<total>\d+)MiB\s*\|\s*(?P<util>\d+)%"
    r"\s+(?P<mode>\S.*?)\s*\|$"
)


def _telemetry() -> DeviceTelemetry:
    telemetry = sample_device(sample_dock(slot_link=RIG_SLOT))
    fabric = telemetry.dock.fabric
    card = dataclasses.replace(
        fabric.hops[-1],
        bdf=PciBdf(4, 0, 0),
        identity=PciIdentity(vendor_id=0x1002, device_id=0x7590, revision_id=0xC7),
    )
    dock = dataclasses.replace(
        telemetry.dock, fabric=dataclasses.replace(fabric, hops=(*fabric.hops[:-1], card))
    )
    return dataclasses.replace(telemetry, dock=dock)


def _rounded(reading: float | None) -> int:
    assert reading is not None
    return round(reading)


def _direct(**changes: object) -> SmiSnapshot:
    taken = snapshot_from_telemetry(_telemetry(), source=VIEWER, taken_at=NOW - 0.2)
    return dataclasses.replace(taken, **changes)


def _shared(**changes: object) -> SmiSnapshot:
    return _direct(**({"source": JOB, "request_ns": 5} | changes))


def _no_card() -> SmiSnapshot:
    dock = sample_dock(slot_state=SlotState.NO_ENDPOINT, slot_link=None)
    dock = dataclasses.replace(
        dock, fabric=dataclasses.replace(dock.fabric, hops=dock.fabric.hops[:-1])
    )
    telemetry = DeviceTelemetry(
        dock=dock,
        gpu=None,
        vram_total_bytes=0,
        vram_allocated_bytes=0,
        vram_cached_bytes=0,
        gpu_unavailable_reason="no card answers",
    )
    return snapshot_from_telemetry(telemetry, source=VIEWER, taken_at=NOW)


def rtx_4090_dock() -> ChestnutDockTelemetry:
    """Return the dock as the rig read it with the RTX 4090 at 02:00.0, before its firmware ran."""
    dock = sample_dock(slot_link=RIG_SLOT)
    fabric = dock.fabric
    card = dataclasses.replace(
        fabric.hops[-1],
        bdf=PciBdf(2, 0, 0),
        identity=PciIdentity(vendor_id=0x10DE, device_id=0x2684, revision_id=0xA1),
    )
    return dataclasses.replace(
        dock, fabric=dataclasses.replace(fabric, hops=(*fabric.hops[:-1], card))
    )


def rtx_4090_idle() -> GpuTelemetry:
    """Return the readings the RTX 4090's firmware wrote at idle."""
    return nv_gpu_telemetry(decode_shared_data(idle_page()))


def _nvidia_starting() -> SmiSnapshot:
    return nvidia_snapshot(
        rtx_4090_dock(), None, source=VIEWER, taken_at=NOW, why=nvidia_firmware_starting()
    )


def _nvidia_running() -> SmiSnapshot:
    return nvidia_snapshot(rtx_4090_dock(), rtx_4090_idle(), source=VIEWER, taken_at=NOW - 0.2)


def _nvidia_failed() -> SmiSnapshot:
    error = NvBootError(
        NvBootStage.SECOND_LOADER, "the booter failed: mailbox 0x00000BAD 0x00000000"
    )
    why = nvidia_firmware_failed(f"The card's firmware did not start: {error}")
    return nvidia_snapshot(rtx_4090_dock(), None, source=VIEWER, taken_at=NOW, why=why)


def _silent_owner() -> SmiSnapshot:
    return SmiSnapshot(taken_at=NOW, source=JOB, request_ns=5, unanswered=True)


def _refusing_owner() -> SmiSnapshot:
    return SmiSnapshot(
        taken_at=NOW, source=JOB, request_ns=5, error="StreamCaptureError: capturing a graph"
    )


SNAPSHOTS: dict[str, Callable[[], SmiSnapshot]] = {
    "direct": _direct,
    "shared": _shared,
    "stale": lambda: _shared(unanswered=True, taken_at=NOW - 42.0),
    "no_card": _no_card,
    "silent_owner": _silent_owner,
    "refusing_owner": _refusing_owner,
    "long_names": lambda: _shared(
        name="AMD Radeon RX 9060 XT Founders Limited Edition",
        source=dataclasses.replace(JOB, cmdline="python " + "very/long/path/" * 12 + "train.py"),
    ),
    "hot": lambda: _shared(
        fan_percent=100, temperature_c=104.6, power_w=131.6, utilization_percent=100
    ),
    "nvidia_starting": _nvidia_starting,
    "nvidia_running": _nvidia_running,
    "nvidia_failed": _nvidia_failed,
}


def _gpu_query(snapshot: SmiSnapshot, names: str, form: str) -> str:
    """Return what ``chestnut-smi --query-gpu=names --format=form`` prints for this reading."""
    run = _Run(snapshot)
    run(f"--query-gpu={names}", f"--format={form}")
    return run.text


def _apps_query(snapshot: SmiSnapshot, names: str, form: str) -> str:
    run = _Run(snapshot)
    run(f"--query-compute-apps={names}", f"--format={form}")
    return run.text


def _bars(line: str) -> list[int]:
    return [index for index, char in enumerate(line) if char in "|+"]


def test_the_table_has_nvidia_smis_frame_line_for_line() -> None:
    ours = smi.render_table(_direct(), now=NOW).splitlines()

    # Everything but the date, the title line and the two rows of readings is identical.
    same = [1, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    assert [ours[index] for index in same] == [NVIDIA[index] for index in same]
    assert [_bars(ours[index]) for index in (2, 8, 9)] == [
        _bars(NVIDIA[index]) for index in (2, 8, 9)
    ]


def test_the_title_line_keeps_the_driver_version_where_nvidia_smi_has_it() -> None:
    title = smi.render_table(_direct(), now=NOW).splitlines()[2]

    assert title.index("Driver Version:") == NVIDIA[2].index("Driver Version:")
    assert title.startswith(f"| CHESTNUT-SMI {__version__} ")
    assert f"Driver Version: {__version__} " in title
    assert "Dock: 8516b768-CLEAN" in title


def test_the_date_line_looks_like_nvidia_smis() -> None:
    date = smi.render_table(_direct(), now=NOW).splitlines()[0]

    shape = r"[A-Z][a-z]{2} [A-Z][a-z]{2} [ \d]\d \d\d:\d\d:\d\d \d{4}"
    assert re.fullmatch(shape, date)
    assert re.fullmatch(shape, NVIDIA[0])


def test_a_parser_written_for_nvidia_smi_reads_our_rows() -> None:
    snapshot = _shared()
    gpu = _telemetry().gpu
    assert gpu is not None
    ours = smi.render_table(snapshot, now=NOW).splitlines()

    theirs = READINGS_ROW.match(NVIDIA[9])
    found = READINGS_ROW.match(ours[9])

    assert theirs is not None
    assert theirs["power"] == "13"
    assert found is not None
    assert found.groupdict() == {
        "fan": str(gpu.fan_percent),
        "temp": str(_rounded(gpu.temperature_c)),
        "perf": "N/A",
        "power": str(_rounded(gpu.power_w)),
        "cap": str(_rounded(gpu.power_limit_w)),
        "used": "1536",
        "total": "16384",
        "util": str(gpu.utilization_percent),
        "mode": "E. Process",
    }
    # Each value ends in the column where nvidia-smi's ends.
    for unit in ("C ", "W /", "W |", "MiB /", "MiB |", "% "):
        assert ours[9].rindex(unit) == NVIDIA[9].rindex(unit), unit
    assert ours[8].index("AMD Radeon RX 9060") == NVIDIA[8].index("NVIDIA GeForce RTX 4090")
    assert ours[8].index("00000000:04:00.0") == NVIDIA[8].index("00000000:01:00.0")
    assert ours[8].count("N/A") == 3


@pytest.mark.parametrize("name", SNAPSHOTS)
def test_every_table_keeps_its_frame_whatever_the_readings(name: str) -> None:
    lines = smi.render_table(SNAPSHOTS[name](), now=NOW).splitlines()

    assert {len(line) for line in lines[1:] if line} == {WIDTH}
    # Three boxes, a blank line between them.
    assert sum(1 for line in lines if not line) == 2
    for line in lines[1:]:
        assert not line or (line[0] in "|+" and line[-1] in "|+")
    assert lines[8][0] == lines[9][0] == "|"
    assert _bars(lines[8]) == _bars(NVIDIA[8])
    assert _bars(lines[9]) == _bars(NVIDIA[9])


@pytest.mark.parametrize("name", SNAPSHOTS)
def test_the_table_matches_its_reviewed_copy(name: str) -> None:
    table = smi.render_table(SNAPSHOTS[name](), now=NOW)
    # The date and the title line change with the day and the version.
    body = "\n".join(table.splitlines()[3:]) + "\n"

    assert body == (GOLDEN / f"chestnut_smi_{name}.txt").read_text()


def test_the_list_is_one_line_a_card_and_never_shows_an_identifier() -> None:
    assert smi.render_list(_direct()) == "GPU 0: AMD Radeon RX 9060 (UUID: N/A)\n"
    assert smi.render_list(_no_card()) == "GPU 0: N/A (UUID: N/A)\n"


def test_a_query_prints_nvidia_smis_csv() -> None:
    gpu = _telemetry().gpu
    assert gpu is not None
    fields = (
        "index,name,pci.bus_id,driver_version,fan.speed,temperature.gpu,pstate,power.draw,"
        "power.limit,memory.used,memory.total,utilization.gpu,clocks.current.graphics"
    )

    header, row = _gpu_query(_shared(), fields, "csv").splitlines()

    assert header == (
        "index, name, pci.bus_id, driver_version, fan.speed [%], temperature.gpu, pstate, "
        "power.draw [W], power.limit [W], memory.used [MiB], memory.total [MiB], "
        "utilization.gpu [%], clocks.current.graphics [MHz]"
    )
    assert row == (
        f"0, AMD Radeon RX 9060, 00000000:04:00.0, {__version__}, {gpu.fan_percent} %, "
        f"{_rounded(gpu.temperature_c)}, N/A, {gpu.power_w:.2f} W, {gpu.power_limit_w:.2f} W, "
        f"1536 MiB, 16384 MiB, {gpu.utilization_percent} %, {gpu.clock_mhz} MHz"
    )


def test_noheader_and_nounits_do_what_they_do_in_nvidia_smi() -> None:
    gpu = _telemetry().gpu
    assert gpu is not None
    query = "power.draw,memory.used,clocks.gr,gpu_name,uuid"

    bare = _gpu_query(_shared(), query, "csv,noheader,nounits")
    no_units = _gpu_query(_shared(), query, "csv,nounits")
    no_header = _gpu_query(_shared(), "name, power.draw", "csv, noheader")

    values = f"{gpu.power_w:.2f}, 1536, {gpu.clock_mhz}, AMD Radeon RX 9060, N/A\n"
    assert bare == values
    # Units stay in the header, and an alias is printed under the field's own name.
    assert no_units == (
        "power.draw [W], memory.used [MiB], clocks.current.graphics [MHz], name, uuid\n" + values
    )
    assert no_header == f"AMD Radeon RX 9060, {gpu.power_w:.2f} W\n"


def test_the_fields_that_describe_the_link_and_the_dock() -> None:
    query = (
        "pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,"
        "memory.free,compute_mode,count,temperature.gpu.hotspot,usb.speed,dock.firmware,"
        "slot.state,snapshot.pid,snapshot.age,serial,gpu_serial,vbios_version"
    )
    gpu = _telemetry().gpu
    assert gpu is not None

    header, row = _gpu_query(_shared(), query, "csv").splitlines()

    assert header.endswith(
        "usb.speed, dock.firmware, slot.state, snapshot.pid, snapshot.age [s], serial, "
        "serial, vbios_version"
    )
    assert row == (
        f"3, 3, 2, 4, 14848 MiB, Exclusive_Process, 1, {_rounded(gpu.hotspot_temperature_c)}, "
        "SuperSpeedPlus 10/20 Gbps, 8516b768-CLEAN, endpoint_present, 51234, 0.2 s, N/A, N/A, "
        "N/A"
    )


def test_the_timestamp_field_has_nvidia_smis_shape() -> None:
    stamp = _gpu_query(_shared(), "timestamp", "csv,noheader")

    assert re.fullmatch(r"\d{4}/\d\d/\d\d \d\d:\d\d:\d\d\.\d{3}\n", stamp)


def test_every_reading_a_snapshot_lacks_is_printed_as_not_available() -> None:
    # The card is there, but its sensors did not answer: a reading with gaps in it.
    no_sensors = snapshot_from_telemetry(
        sample_device(gpu_unavailable_reason="the SMU did not answer"), source=VIEWER, taken_at=NOW
    )

    row = _gpu_query(no_sensors, ",".join(GPU_FIELD_NAMES), "csv,noheader,nounits")

    values = dict(zip(GPU_FIELD_NAMES, row.strip().split(", "), strict=True))
    sensors = {
        "fan.speed",
        "fan.rpm",
        "temperature.gpu",
        "temperature.gpu.hotspot",
        "temperature.memory",
        "power.draw",
        "power.limit",
        "utilization.gpu",
        "utilization.memory",
        "clocks.current.graphics",
        "clocks.current.memory",
    }
    assert sensors <= set(values)
    assert {name: values[name] for name in sensors} == dict.fromkeys(sensors, "N/A")
    # What the dock and the link gave is still there, and nothing is printed as Python's None.
    assert values["usb.speed"] == "SuperSpeedPlus 10/20 Gbps"
    assert values["memory.total"] == "16384"
    assert "None" not in row


def test_the_cards_serial_number_never_reaches_any_output() -> None:
    marked = dataclasses.replace(
        snapshot_from_telemetry(with_serial_canary(_telemetry()), source=JOB, taken_at=NOW),
        request_ns=5,
    )
    query = ",".join(GPU_FIELD_NAMES)
    everything = (
        smi.render_table(marked, now=NOW)
        + smi.render_list(marked)
        + _gpu_query(marked, query, "csv")
        + _apps_query(marked, "pid,name,used_memory,gpu_serial", "csv")
        + repr(marked)
    )

    assert serial_canary_leaks(everything) == []
    assert serial_canary_leaks(SERIAL_CANARY.hex()) == ["hex"]
    for field in ("serial", "uuid", "gpu_serial", "gpu_uuid"):
        assert _gpu_query(_shared(), field, "csv,noheader") == "N/A\n"


def test_the_compute_apps_query_lists_the_owner() -> None:
    query = "pid,name,used_memory,gpu_name,gpu_bus_id,gpu_uuid"

    shared = _apps_query(_shared(), query, "csv")
    direct = _apps_query(_direct(), query, "csv,nounits")
    silent = _apps_query(_silent_owner(), "pid,used_memory", "csv,noheader")

    head = "pid, process_name, used_gpu_memory [MiB], gpu_name, gpu_bus_id, gpu_uuid\n"
    assert shared == head + (
        "51234, python train.py --steps 9000, 1536 MiB, AMD Radeon RX 9060, 00000000:04:00.0, N/A\n"
    )
    assert direct == head
    assert silent == "51234, N/A\n"


@pytest.mark.parametrize(
    ("query", "form", "message"),
    [
        ("bogus.field", "csv", 'Field "bogus.field" is not a valid field to query.\n\n'),
        ("name,,index", "csv", 'Field "" is not a valid field to query.\n\n'),
        ("name", "json", "Format modifier is not recognized.\n"),
        ("name", "csv,pretty", "Format modifier is not recognized.\n"),
        ("name", "noheader", "Format modifier is not recognized.\n"),
    ],
)
def test_a_bad_query_fails_the_way_nvidia_smi_does(query: str, form: str, message: str) -> None:
    run = _Run(_shared())

    assert run(f"--query-gpu={query}", f"--format={form}") == 2

    # On standard output, where nvidia-smi puts it, and before anything is read.
    assert (run.text, run.err, run.timeouts) == (message, [], [])


class _Run:
    def __init__(self, snapshot: SmiSnapshot | smi.SmiError | None) -> None:
        self.snapshot = snapshot
        self.timeouts: list[float] = []
        self.out: list[str] = []
        self.err: list[str] = []
        self.sleeps: list[float] = []
        self.stop_after = 3
        self.clock = NOW
        self.read_seconds = 0.0
        # A real clock has moved on every time it is looked at.
        self.tick = 0.0

    def read(self, timeout: float) -> SmiSnapshot | None:
        self.timeouts.append(timeout)
        self.clock += self.read_seconds
        if isinstance(self.snapshot, smi.SmiError):
            raise self.snapshot
        return self.snapshot

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.clock += seconds
        if len(self.sleeps) >= self.stop_after:
            raise KeyboardInterrupt

    def now(self) -> float:
        self.clock += self.tick
        return self.clock

    def __call__(self, *argv: str) -> int:
        return smi.run(
            argv,
            read=self.read,
            out=self.out.append,
            err=self.err.append,
            sleep=self.sleep,
            now=self.now,
        )

    @property
    def text(self) -> str:
        return "".join(self.out)


def test_with_no_arguments_it_prints_the_table() -> None:
    run = _Run(_shared())

    assert run() == 0
    assert run.text == smi.render_table(_shared(), now=NOW)
    assert run.timeouts == [2.0]
    assert run.err == []


def test_the_flags_nvidia_smi_users_reach_for() -> None:
    run = _Run(_shared())

    assert run("-L") == 0
    assert run("--list-gpus") == 0
    assert run("-i", "0", "--query-gpu=index,name", "--format=csv,noheader") == 0
    assert run("--id=0", "--query-compute-apps=pid", "--format=csv,noheader", "--timeout", "5") == 0

    one = "GPU 0: AMD Radeon RX 9060 (UUID: N/A)\n"
    assert run.text == one + one + "0, AMD Radeon RX 9060\n" + "51234\n"
    assert run.timeouts == [2.0, 2.0, 2.0, 5.0]


def test_no_dock_and_no_such_card_fail_like_nvidia_smi() -> None:
    nothing = _Run(None)
    other = _Run(_shared())

    assert nothing() == 6
    assert other("-i", "1") == 6
    assert other("--id=GPU-1234") == 6

    # nvidia-smi prints this on standard output, where `out=$(nvidia-smi ...)` sees it.
    assert nothing.out == other.out[:1] == ["No devices were found\n"]
    assert nothing.err == other.err == []
    assert other.timeouts == []


def test_a_dock_that_cannot_be_read_fails_with_the_reason() -> None:
    run = _Run(smi.SmiError("The dock answered but the card did not.\n", code=9))

    assert run() == 9
    assert (run.out, run.err) == ([], ["The dock answered but the card did not.\n"])


def test_a_bad_query_fails_before_the_device_is_touched() -> None:
    run = _Run(_shared())

    assert run("--query-gpu=bogus.field", "--format=csv") == 2
    assert run("--query-gpu=name", "--format=csv,pretty") == 2

    assert run.timeouts == []
    assert run.out == [
        'Field "bogus.field" is not a valid field to query.\n\n',
        "Format modifier is not recognized.\n",
    ]
    assert run.err == []


def test_a_query_without_a_format_prints_csv_as_nvidia_smi_does() -> None:
    run = _Run(_shared())

    assert run("--query-gpu=name") == 0
    assert run("--query-compute-apps=pid") == 0

    assert run.text == "name\nAMD Radeon RX 9060\n" + "pid\n51234\n"


def test_an_option_that_does_not_exist_fails_the_way_nvidia_smi_does() -> None:
    run = _Run(_shared())

    assert run("--bogus") == 255
    assert run("--format=csv") == 255

    assert run.out == [
        "ERROR: Option --bogus is not recognized. Please run 'chestnut-smi -h'.\n\n",
        "ERROR: Option --format=csv is not recognized. Please run 'chestnut-smi -h'.\n\n",
    ]
    assert run.err == []
    assert run.timeouts == []


@pytest.mark.parametrize("flag", ["-q", "--query", "-x", "--xml-format"])
def test_what_is_not_built_says_so_instead_of_printing_something_else(flag: str) -> None:
    run = _Run(_shared())

    assert run(flag) == 2
    assert "not supported" in run.text
    assert run.err == []
    assert run.timeouts == []


def test_looping_prints_until_interrupted_and_the_csv_header_only_once() -> None:
    table = _Run(_shared())
    csv = _Run(_shared())
    fast = _Run(_shared())

    assert table("-l", "2") == 0
    assert csv("--query-gpu=index", "--format=csv", "--loop=1") == 0
    assert fast("-lms", "250", "-L") == 0

    assert table.text == "".join(
        smi.render_table(_shared(), now=NOW + 2.0 * turn) for turn in range(3)
    )
    assert table.sleeps == [2.0, 2.0, 2.0]
    assert csv.text == "index\n0\n0\n0\n"
    assert fast.sleeps == [0.25, 0.25, 0.25]


def test_the_loop_flag_alone_means_every_five_seconds_as_in_nvidia_smi() -> None:
    short = _Run(_shared())
    long = _Run(_shared())

    assert short("-l", "--query-gpu=index", "--format=csv,noheader") == 0
    assert long("--loop") == 0

    assert short.sleeps == long.sleeps == [5.0, 5.0, 5.0]


def test_a_loop_keeps_its_cadence_whatever_a_reading_takes() -> None:
    # nvidia-smi -lms 500 prints lines exactly 500 ms apart.
    quick = _Run(_shared())
    quick.read_seconds = 0.3
    slow = _Run(_shared())
    slow.read_seconds = 1.5

    assert quick("-lms", "1000", "-L") == 0
    assert slow("-l", "1", "-L") == 0

    assert quick.sleeps == pytest.approx([0.7, 0.7, 0.7])
    # A reading that overruns its turn is followed at once, and the lost time is not owed.
    assert slow.sleeps == [0.0, 0.0, 0.0]


def test_a_loop_never_asks_to_sleep_for_less_than_nothing() -> None:
    # time.sleep raises on a negative number, which would end the loop.
    run = _Run(_shared())
    run.read_seconds = 0.4
    run.tick = 0.001

    assert run("-lms", "100", "-L") == 0

    assert run.sleeps == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("flags", [("-l", "0"), ("-lms", "0"), ("-l", "-1"), ("--loop-ms=-5",)])
def test_a_loop_interval_must_be_more_than_nothing(flags: tuple[str, ...]) -> None:
    run = _Run(_shared())

    assert run(*flags) == 2

    assert run.text == (
        "Provided [-l(ms) | --loop(-ms)=] value is incorrect. "
        "Loop frequency must be greater than 0.\n\n"
    )
    assert run.timeouts == []


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("silent_owner", "Process 51234 holds the device and did not answer within 2 s.\n"),
        ("stale", "Process 51234 holds the device and did not answer within 2 s.\n"),
        (
            "refusing_owner",
            "Process 51234 could not read the device: StreamCaptureError: capturing a graph\n",
        ),
    ],
)
def test_without_a_fresh_reading_a_script_gets_no_numbers_and_a_failing_status(
    name: str, reason: str
) -> None:
    table = _Run(SNAPSHOTS[name]())
    query = _Run(SNAPSHOTS[name]())
    apps = _Run(SNAPSHOTS[name]())

    assert table() == 9
    assert query("--query-gpu=temperature.gpu,power.draw", "--format=csv,noheader,nounits") == 9
    assert apps("--query-compute-apps=pid", "--format=csv,noheader") == 9

    # A person still gets the table, which says what happened. A script must not mistake
    # an old or missing reading for a current one, so a query prints no row.
    assert table.text == smi.render_table(SNAPSHOTS[name](), now=NOW)
    assert query.text == ""
    # Which process holds the device is known without a reading.
    assert apps.text == "51234\n"
    assert table.err == query.err == apps.err == [reason]


def test_a_loop_goes_on_past_a_reading_the_owner_did_not_give() -> None:
    run = _Run(_silent_owner())

    assert run("-l", "1", "--query-gpu=power.draw", "--format=csv") == 0

    assert run.text == "power.draw [W]\n"
    assert len(run.err) == 3


def test_a_process_name_cannot_break_a_row() -> None:
    odd = _shared(source=dataclasses.replace(JOB, cmdline="python a.py --tags x, y\n--more\tz"))

    table = smi.render_table(odd, now=NOW)
    row = _apps_query(odd, "pid,name,used_memory", "csv,noheader")

    assert {len(line) for line in table.splitlines()[1:] if line} == {WIDTH}
    assert "python a.py --tags x, y --more z" in table
    assert row == "51234, python a.py --tags x y --more z, 1536 MiB\n"


def test_output_can_go_to_a_file_instead(tmp_path: Path) -> None:
    run = _Run(_shared())
    target = tmp_path / "out.csv"

    assert run("--query-gpu=index,name", "--format=csv", "-f", str(target)) == 0

    assert run.out == []
    assert target.read_text() == "index, name\n0, AMD Radeon RX 9060\n"


def test_the_field_help_lists_what_is_filled_in() -> None:
    run = _Run(_shared())

    assert run("--help-query-gpu") == 0
    assert run("--help-query-compute-apps") == 0
    assert run("--version") == 0

    for name in ("temperature.gpu", "usb.speed", "snapshot.age", "used_gpu_memory"):
        assert f'"{name}"' in run.text
    assert "N/A" in run.text
    assert f"CHESTNUT-SMI version  : {__version__}\n" in run.text
    assert run.timeouts == []


class _OpenedDevice:
    """Stands in for the open device: one reading, and a close that may fail."""

    def __init__(self, telemetry: DeviceTelemetry, close_error: Exception | None = None) -> None:
        self._telemetry = telemetry
        self._close_error = close_error

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._close_error is not None:
            raise self._close_error

    def read_telemetry(self) -> DeviceTelemetry:
        return self._telemetry


def _free_device(monkeypatch: pytest.MonkeyPatch, device: _OpenedDevice) -> None:
    monkeypatch.setattr("chestnut_pci.usb.discover_usb_devices", lambda: ("a dock",))
    monkeypatch.setattr(_cli.MemoryContext, "open", lambda **_kwargs: device)


def test_a_reading_that_holds_an_error_finding_is_still_shown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # chestnut-smi shows readings and never judges them: a latched link error belongs in
    # the Dock box, and is not a failure to read the device.
    faulted = sample_device(sample_dock(slot_aer=sample_aer(uncorrectable=COMPLETION_TIMEOUT)))
    assert FindingSeverity.ERROR in {finding.severity for finding in assess_telemetry(faulted)}
    _free_device(monkeypatch, _OpenedDevice(faulted))

    snapshot = smi.read_snapshot(2.0)

    assert snapshot is not None
    assert snapshot.has_readings
    assert FindingSeverity.ERROR in {finding.severity for finding in snapshot.findings}


def test_a_device_that_was_read_but_would_not_close_is_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operation = "libusb_close"
    _free_device(monkeypatch, _OpenedDevice(_telemetry(), LibUsbError(operation, -1)))

    with pytest.raises(smi.SmiError) as caught:
        smi.read_snapshot(2.0)

    assert caught.value.code == 9
    assert "closing the device failed" in str(caught.value)


def _reading_of(
    monkeypatch: pytest.MonkeyPatch,
    reading: DeviceTelemetry | SmiSnapshot | Exception | None,
) -> SmiSnapshot | None:
    """Read with no dock (None), a failing search or read (an error), or this reading."""

    def discover() -> tuple[object, ...]:
        if isinstance(reading, Exception) and not isinstance(reading, _cli.UnreadableError):
            raise reading
        return () if reading is None else ("a dock",)

    def take_reading(_devices: object, **_kwargs: object) -> DeviceTelemetry | SmiSnapshot:
        assert reading is not None
        if isinstance(reading, Exception):
            raise reading
        return reading

    monkeypatch.setattr("chestnut_pci.usb.discover_usb_devices", discover)
    monkeypatch.setattr(_cli, "take_reading", take_reading)
    return smi.read_snapshot(2.0)


def test_reading_gives_nothing_when_no_dock_is_attached(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _reading_of(monkeypatch, None) is None


def test_reading_a_free_device_gives_a_snapshot_of_our_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = _reading_of(monkeypatch, _telemetry())

    assert snapshot is not None
    assert not snapshot.shared
    assert snapshot.has_readings
    assert snapshot.name == "AMD Radeon RX 9060"


def test_reading_a_busy_device_gives_its_owners_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _reading_of(monkeypatch, _shared()) == _shared()


@pytest.mark.parametrize(
    "failure",
    [
        _cli.UnreadableError(
            _cli.TelemetryResult(
                status=_cli.CheckStatus.FAIL,
                summary="no card answers",
                remediation="Check that a card is seated.",
            )
        ),
        LibUsbError("libusb_init", -99),
        OSError("libusb is not installed"),
    ],
)
def test_a_device_that_is_there_but_was_not_read_cleanly_is_an_error(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    with pytest.raises(smi.SmiError) as caught:
        _reading_of(monkeypatch, failure)

    assert caught.value.code == 9
    assert str(failure) in str(caught.value)
    if isinstance(failure, _cli.UnreadableError):
        assert str(caught.value) == "no card answers\nCheck that a card is seated.\n"


def test_the_rtx_4090_row_shows_its_performance_state_and_na_where_it_has_no_reading() -> None:
    lines = smi.render_table(_nvidia_running(), now=NOW).splitlines()

    assert "NVIDIA GeForce RTX 4090" in lines[8]
    assert lines[8].index("NVIDIA GeForce RTX 4090") == NVIDIA[8].index("NVIDIA GeForce RTX 4090")
    assert lines[8].index("00000000:02:00.0") == NVIDIA[8].index("00000000:01:00.0")
    # No fan reading; the firmware left its memory figures unwritten.
    assert lines[9].split() == [
        "|", "N/A", "33C", "P8", "52W", "/", "450W", "|", "N/A", "/", "N/A", "|", "0%", "E.",
        "Process", "|",
    ]  # fmt: skip
    assert lines[9].rindex("C ") == NVIDIA[9].rindex("C ")
    assert lines[9].rindex("W /") == NVIDIA[9].rindex("W /")
    assert lines[9].index("P8") == NVIDIA[9].index("P8")


def test_the_rtx_4090_queries_and_lists_like_nvidia_smi() -> None:
    running = _nvidia_running()

    assert _gpu_query(running, "name,temperature.gpu,power.draw,pstate,fan.speed", "csv") == (
        "name, temperature.gpu, power.draw [W], pstate, fan.speed [%]\n"
        "NVIDIA GeForce RTX 4090, 33, 52.30 W, P8, N/A\n"
    )
    assert smi.render_list(running) == "GPU 0: NVIDIA GeForce RTX 4090 (UUID: N/A)\n"
    # An AMD card has no performance state to report.
    assert _gpu_query(_shared(), "pstate", "csv,noheader") == "N/A\n"


def test_the_rtx_4090_is_named_whatever_its_revision() -> None:
    dock = rtx_4090_dock()
    card = dataclasses.replace(
        dock.fabric.hops[-1],
        identity=PciIdentity(vendor_id=0x10DE, device_id=0x2684, revision_id=0xA2),
    )
    dock = dataclasses.replace(
        dock, fabric=dataclasses.replace(dock.fabric, hops=(*dock.fabric.hops[:-1], card))
    )

    snapshot = nvidia_snapshot(dock, rtx_4090_idle(), source=VIEWER, taken_at=NOW)

    assert snapshot.name == "NVIDIA GeForce RTX 4090"
