import dataclasses
import errno
import json
import os
import stat
from collections.abc import Callable
from pathlib import Path

import pytest

from chestnut_pci import PciIdentity
from chestnut_pci.pci import PciBdf
from chestnut_pci.telemetry import SlotState
from chestnut_pci.usb import UsbDeviceInfo
from chestnut_runtime.device_lock import DeviceLock
from chestnut_runtime.gpu_telemetry import DeviceTelemetry, TelemetryFindingCode
from chestnut_runtime.smi_snapshot import (
    SmiSnapshot,
    SnapshotSource,
    ask_owner,
    pending_request,
    read_answer,
    remove_telemetry_files,
    snapshot_from_telemetry,
    telemetry_answer_path,
    telemetry_request_path,
    touch_request,
    write_answer,
)
from tests.unit.runtime.telemetry_samples import (
    GIB,
    RIG_SLOT,
    sample_device,
    sample_dock,
    serial_canary_leaks,
    with_serial_canary,
)

SOURCE = SnapshotSource(pid=4242, started_at=1_800_000_000.5, cmdline="python train.py")
RX_9060 = PciIdentity(vendor_id=0x1002, device_id=0x7590, revision_id=0xC7, class_code=0x030000)


def _with_card(telemetry: DeviceTelemetry, identity: PciIdentity = RX_9060) -> DeviceTelemetry:
    fabric = telemetry.dock.fabric
    card = dataclasses.replace(fabric.hops[-1], bdf=PciBdf(4, 0, 0), identity=identity)
    dock = dataclasses.replace(
        telemetry.dock, fabric=dataclasses.replace(fabric, hops=(*fabric.hops[:-1], card))
    )
    return dataclasses.replace(telemetry, dock=dock)


def _snapshot(telemetry: DeviceTelemetry | None = None, **changes: object) -> SmiSnapshot:
    readings = _with_card(sample_device()) if telemetry is None else telemetry
    taken = snapshot_from_telemetry(readings, source=SOURCE, taken_at=1_800_000_100.25)
    return dataclasses.replace(taken, **changes)


def test_a_snapshot_carries_the_card_the_way_nvidia_smi_names_things() -> None:
    telemetry = _with_card(sample_device(sample_dock(slot_link=RIG_SLOT)))
    gpu = telemetry.gpu
    assert gpu is not None

    snapshot = snapshot_from_telemetry(telemetry, source=SOURCE, taken_at=5.0)

    assert snapshot.name == "AMD Radeon RX 9060"
    assert snapshot.bus_id == "00000000:04:00.0"
    assert (snapshot.power_w, snapshot.power_limit_w) == (gpu.power_w, gpu.power_limit_w)
    assert snapshot.temperature_c == gpu.temperature_c
    assert snapshot.hotspot_temperature_c == gpu.hotspot_temperature_c
    assert snapshot.utilization_percent == gpu.utilization_percent
    assert (snapshot.fan_percent, snapshot.fan_rpm) == (gpu.fan_percent, gpu.fan_rpm)
    assert (snapshot.clock_mhz, snapshot.memory_clock_mhz) == (gpu.clock_mhz, gpu.memory_clock_mhz)
    # Everything the job has mapped: live allocations plus what it keeps for reuse.
    assert snapshot.memory_used_bytes == GIB + GIB // 2
    assert snapshot.memory_total_bytes == 16 * GIB
    # The slot is the wire that limits the card, so it is the link nvidia-smi's fields mean.
    assert (snapshot.link_gen_current, snapshot.link_gen_max) == (3, 3)
    assert (snapshot.link_width_current, snapshot.link_width_max) == (2, 4)
    assert snapshot.usb_speed == "SuperSpeedPlus 10/20 Gbps"
    assert snapshot.dock_firmware == "8516b768-CLEAN"
    assert snapshot.slot_state == SlotState.ENDPOINT_PRESENT.value
    assert snapshot.slot == "slot Gen3 x2 of Gen3 x4"
    assert snapshot.link_errors is False
    assert [finding.code for finding in snapshot.findings] == [
        TelemetryFindingCode.SLOT_LINK_DOWNGRADED
    ]
    assert snapshot.summary == telemetry.summary()
    assert snapshot.readings == telemetry.to_dict()
    assert (snapshot.taken_at, snapshot.source, snapshot.request_ns) == (5.0, SOURCE, None)
    assert snapshot.has_readings
    assert not snapshot.shared


def test_a_card_this_runtime_has_not_met_is_named_by_its_ids_not_guessed() -> None:
    other_revision = dataclasses.replace(RX_9060, revision_id=0xC0)
    assert _snapshot(_with_card(sample_device(), other_revision)).name == "PCI device 1002:7590"


@pytest.mark.parametrize(
    ("device_id", "revision_id", "name"),
    [
        (0x2684, 0xA1, "NVIDIA GeForce RTX 4090"),
        (0x2684, 0xA2, "NVIDIA GeForce RTX 4090"),
        (0x2704, 0xA1, "NVIDIA GeForce RTX 4080"),
        (0x2204, 0xA1, "NVIDIA GeForce RTX 3090"),
        (0x2B85, 0xA1, "NVIDIA GeForce RTX 5090"),
        (0x27B0, 0xA1, "NVIDIA card (device 0x27B0)"),
    ],
)
def test_an_nvidia_card_is_named_by_its_device_id_whatever_its_revision(
    device_id: int, revision_id: int, name: str
) -> None:
    card = PciIdentity(0x10DE, device_id, revision_id=revision_id, class_code=0x030000)
    assert _snapshot(_with_card(sample_device(), card)).name == name


def test_a_dock_without_a_card_has_no_card_readings() -> None:
    empty = sample_dock(slot_state=SlotState.NO_ENDPOINT, slot_link=None)
    bridges_only = dataclasses.replace(
        empty, fabric=dataclasses.replace(empty.fabric, hops=empty.fabric.hops[:-1])
    )
    telemetry = DeviceTelemetry(
        dock=bridges_only,
        gpu=None,
        vram_total_bytes=0,
        vram_allocated_bytes=0,
        vram_cached_bytes=0,
        gpu_unavailable_reason="no card answers",
    )

    snapshot = snapshot_from_telemetry(telemetry, source=SOURCE, taken_at=1.0)

    assert (snapshot.name, snapshot.bus_id, snapshot.power_w, snapshot.fan_percent) == (
        None,
        None,
        None,
        None,
    )
    assert snapshot.link_gen_current is None
    assert snapshot.slot_state == SlotState.NO_ENDPOINT.value
    assert snapshot.usb_speed == "SuperSpeedPlus 10/20 Gbps"


def test_a_snapshot_survives_the_trip_through_json() -> None:
    snapshot = _snapshot(request_ns=77, error=None)

    again = SmiSnapshot.from_dict(json.loads(json.dumps(snapshot.to_dict())))

    assert again == snapshot
    assert again.shared


def test_only_the_viewer_can_say_that_an_owner_did_not_answer() -> None:
    # "Unanswered" is the viewer's own conclusion; an answer file cannot claim it.
    unanswered = _snapshot(request_ns=77, unanswered=True)

    payload = unanswered.to_dict()

    assert "unanswered" not in payload
    assert not SmiSnapshot.from_dict(payload | {"unanswered": True}).unanswered


def test_the_age_of_a_reading_is_never_negative() -> None:
    # The owner stamps the reading with its own clock, which may run ahead of the viewer's.
    snapshot = _snapshot()

    assert snapshot.age(snapshot.taken_at + 1.5) == 1.5
    assert snapshot.age(snapshot.taken_at - 30.0) == 0.0


def test_a_snapshot_that_only_says_why_reading_failed_survives_too() -> None:
    failed = SmiSnapshot(taken_at=3.0, source=SOURCE, request_ns=9, error="capturing a graph")

    again = SmiSnapshot.from_dict(json.loads(json.dumps(failed.to_dict())))

    assert again == failed
    assert not again.has_readings


@pytest.mark.parametrize(
    "spoil",
    [
        lambda d: d.update(version=2),
        lambda d: d.update(taken_at="now"),
        lambda d: d.update(taken_at=float("nan")),
        lambda d: d.update(power_w="7"),
        lambda d: d.update(fan_percent=True),
        lambda d: d.update(memory_total_bytes=None),
        lambda d: d.update(source={"pid": "1", "started_at": 1.0, "cmdline": ""}),
        lambda d: d.update(source=None),
        lambda d: d.update(findings=[{"code": "made_up", "severity": "info", "summary": ""}]),
        lambda d: d.update(findings="none"),
        lambda d: d.update(readings=[1, 2]),
    ],
)
def test_a_malformed_snapshot_is_refused(spoil: Callable[[dict[str, object]], None]) -> None:
    payload = _snapshot(request_ns=1).to_dict()
    spoil(payload)

    with pytest.raises(ValueError, match="snapshot"):
        SmiSnapshot.from_dict(payload)


def _lock_path(tmp_path: Path) -> Path:
    return tmp_path / "usb-0-1.lock"


def test_the_two_files_sit_beside_the_lock_file(tmp_path: Path) -> None:
    lock_path = tmp_path / "dock.with.dots.lock"

    assert telemetry_request_path(lock_path) == tmp_path / "dock.with.dots.telemetry-request"
    assert telemetry_answer_path(lock_path) == tmp_path / "dock.with.dots.telemetry.json"


def test_an_answer_is_written_whole_and_private_and_reads_back(tmp_path: Path) -> None:
    lock_path = _lock_path(tmp_path)
    snapshot = _snapshot(request_ns=12)

    write_answer(lock_path, snapshot)

    answer = telemetry_answer_path(lock_path)
    assert stat.S_IMODE(answer.stat().st_mode) == 0o600
    assert [path.name for path in tmp_path.iterdir()] == [answer.name]
    assert read_answer(lock_path) == snapshot


def test_an_answer_never_carries_the_cards_raw_metrics_table(tmp_path: Path) -> None:
    # The raw table holds the card's serial number.
    lock_path = _lock_path(tmp_path)
    marked = with_serial_canary(_with_card(sample_device()))
    write_answer(lock_path, _snapshot(marked, request_ns=1))

    text = telemetry_answer_path(lock_path).read_text()

    assert serial_canary_leaks(text) == []
    assert '"raw"' not in text


@pytest.mark.parametrize("content", ["", "{", "[]", '{"version": 1}', "\x00\x01"])
def test_an_unreadable_answer_is_no_answer(tmp_path: Path, content: str) -> None:
    lock_path = _lock_path(tmp_path)
    assert read_answer(lock_path) is None

    telemetry_answer_path(lock_path).write_text(content)

    assert read_answer(lock_path) is None


def test_touching_a_request_gives_its_time_and_makes_it_pending(tmp_path: Path) -> None:
    lock_path = _lock_path(tmp_path)
    assert pending_request(lock_path) is None

    first = touch_request(lock_path)

    request = telemetry_request_path(lock_path)
    assert stat.S_IMODE(request.stat().st_mode) == 0o600
    assert pending_request(lock_path) == first == request.stat().st_mtime_ns
    assert touch_request(lock_path) >= first


def test_removing_the_files_leaves_the_lock_and_tolerates_absence(tmp_path: Path) -> None:
    lock_path = _lock_path(tmp_path)
    lock_path.write_text("{}")
    touch_request(lock_path)
    write_answer(lock_path, _snapshot(request_ns=1))

    remove_telemetry_files(lock_path)
    remove_telemetry_files(lock_path)

    assert [path.name for path in tmp_path.iterdir()] == [lock_path.name]


def _usb_device() -> UsbDeviceInfo:
    return UsbDeviceInfo(
        vendor_id=0x3801, product_id=0x0001, bus_number=0, device_address=1, product="dock"
    )


class _Owner:
    """Stands in for the owning process: answers when the viewer next sleeps."""

    def __init__(self, lock: DeviceLock, *, source: SnapshotSource | None = None) -> None:
        self.lock = lock
        held = lock.metadata
        self.source = source or SnapshotSource(held.pid, held.started_at, held.cmdline)
        self.answers = True
        self.sleeps = 0
        self.now = 0.0

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps += 1
        self.now += seconds
        request = pending_request(self.lock.lock_path)
        if self.answers and request is not None:
            write_answer(self.lock.lock_path, _snapshot(source=self.source, request_ns=request))


def test_asking_the_owner_returns_its_answer_to_this_request(tmp_path: Path) -> None:
    with DeviceLock.acquire(_usb_device(), lock_dir=tmp_path) as lock:
        owner = _Owner(lock)

        answer = ask_owner(lock.lock_path, timeout=2.0, clock=owner.clock, sleep=owner.sleep)

    assert answer is not None
    assert answer.source.pid == lock.metadata.pid
    assert answer.request_ns == pending_request(lock.lock_path)
    assert not answer.unanswered
    assert owner.sleeps == 1


def test_an_answer_from_before_this_request_is_shown_as_the_last_one(tmp_path: Path) -> None:
    with DeviceLock.acquire(_usb_device(), lock_dir=tmp_path) as lock:
        owner = _Owner(lock)
        write_answer(lock.lock_path, _snapshot(source=owner.source, request_ns=1))
        owner.answers = False

        answer = ask_owner(lock.lock_path, timeout=0.5, clock=owner.clock, sleep=owner.sleep)

    assert answer is not None
    assert answer.unanswered
    assert answer.has_readings
    assert answer.request_ns == 1
    assert owner.now >= 0.5


@pytest.mark.parametrize(
    "impostor",
    [
        lambda held: SnapshotSource(held.pid + 1, held.started_at, held.cmdline),
        lambda held: SnapshotSource(held.pid, held.started_at - 60.0, held.cmdline),
        lambda held: SnapshotSource(held.pid, held.started_at, held.cmdline + " --other"),
    ],
)
def test_an_answer_from_another_process_is_never_shown(
    tmp_path: Path, impostor: Callable[[SnapshotSource], SnapshotSource]
) -> None:
    # A job that crashed leaves its answer behind; the next owner must not inherit it.
    with DeviceLock.acquire(_usb_device(), lock_dir=tmp_path) as lock:
        held = lock.metadata
        stranger = impostor(SnapshotSource(held.pid, held.started_at, held.cmdline))
        owner = _Owner(lock, source=stranger)

        answer = ask_owner(lock.lock_path, timeout=0.2, clock=owner.clock, sleep=owner.sleep)

    assert answer is not None
    assert answer.unanswered
    assert not answer.has_readings
    assert answer.source == SnapshotSource(held.pid, held.started_at, held.cmdline)


def test_there_is_nobody_to_ask_when_the_device_is_free(tmp_path: Path) -> None:
    lock = DeviceLock.acquire(_usb_device(), lock_dir=tmp_path)
    lock.release(clean=True)

    assert ask_owner(lock.lock_path, timeout=1.0) is None
    assert ask_owner(tmp_path / "never-opened.lock", timeout=1.0) is None
    assert pending_request(lock.lock_path) is None


def test_asking_stops_when_the_owner_leaves(tmp_path: Path) -> None:
    lock = DeviceLock.acquire(_usb_device(), lock_dir=tmp_path)
    owner = _Owner(lock)
    owner.answers = False

    def sleep(seconds: float) -> None:
        owner.sleep(seconds)
        lock.release(clean=True)

    assert ask_owner(lock.lock_path, timeout=5.0, clock=owner.clock, sleep=sleep) is None
    assert owner.sleeps == 1


def test_asking_never_follows_a_link_left_where_the_request_goes(tmp_path: Path) -> None:
    lock_path = _lock_path(tmp_path)
    elsewhere = tmp_path / "somebody-elses-file"
    telemetry_request_path(lock_path).symlink_to(elsewhere)

    with pytest.raises(OSError) as refused:  # noqa: PT011 - the errno is checked below
        touch_request(lock_path)

    assert refused.value.errno == errno.ELOOP
    assert not elsewhere.exists()


def _huge_number() -> bytes:
    payload = _snapshot(request_ns=1).to_dict()
    payload["taken_at"] = 10**400
    return json.dumps(payload).encode()


def _padded_answer() -> bytes:
    # A real answer followed by two megabytes of spaces, which is still valid JSON.
    return json.dumps(_snapshot(request_ns=1).to_dict()).encode() + b" " * (2 << 20)


@pytest.mark.parametrize(
    "content",
    [_huge_number, lambda: b"[" * 100_000, _padded_answer],
    ids=["a number too big to be a time", "nesting too deep to parse", "two megabytes"],
)
def test_a_file_that_only_looks_like_an_answer_is_no_answer(
    tmp_path: Path, content: Callable[[], bytes]
) -> None:
    lock_path = _lock_path(tmp_path)
    telemetry_answer_path(lock_path).write_bytes(content())

    assert read_answer(lock_path) is None


def test_an_answer_that_is_not_a_plain_file_is_no_answer_and_is_not_waited_on(
    tmp_path: Path,
) -> None:
    piped = _lock_path(tmp_path)
    os.mkfifo(telemetry_answer_path(piped))
    linked = tmp_path / "linked.lock"
    real = tmp_path / "real.lock"
    write_answer(real, _snapshot(request_ns=1))
    telemetry_answer_path(linked).symlink_to(telemetry_answer_path(real))

    # Reading a pipe nobody writes to would never return.
    assert read_answer(piped) is None
    assert read_answer(linked) is None
    assert read_answer(real) is not None
