import json
import statistics
import subprocess
import sys
import time
from typing import TYPE_CHECKING, TypeVar

import pytest
import torch

from chestnut_pci.mmio import get_mmio_region
from chestnut_pci.telemetry import SlotState
from chestnut_py import register_device
from chestnut_runtime import MemoryContext, amd_smu
from chestnut_runtime.amd_gmc import read_mc_base
from chestnut_runtime.gpu_telemetry import (
    DeviceTelemetry,
    FindingSeverity,
    GpuVendor,
    TelemetryFindingCode,
    assess_telemetry,
)

if TYPE_CHECKING:
    from chestnut_runtime.amd_smu import AmdSmuMetrics
    from chestnut_runtime.gpu_telemetry import GpuTelemetry

_Reading = TypeVar("_Reading", int, float)
_PCIE_WIDTHS = frozenset({1, 2, 4, 8, 12, 16, 32})
_MATMUL_SIZE = 4096
_MATMULS_PER_BURST = 64
_BURSTS = 6
_IDLE_BUSY_PERCENT = 10
_IDLE_SETTLE_SECONDS = 20.0
# Measured on the RX 9060: idle 7-17 W, 2-3 % busy, 30-73 MHz; under this workload 130 W,
# 93-100 % busy, 2400-2560 MHz. The margins are a quarter of those gaps or less.
_LOAD_POWER_MARGIN_W = 30.0
_LOAD_BUSY_MARGIN_PERCENT = 30
_LOAD_CLOCK_MARGIN_MHZ = 500
_MAX_PLAUSIBLE_C = 110.0
_POWER_LIMIT_OVERSHOOT = 1.15
_GETTER_TEMPERATURE_SLACK_C = 8
_GETTER_POWER_SLACK_W = 25.0
_REPEAT_READS = 10
_CLEAR_ATTEMPTS = 3
_STRAY_PAGE_BYTES = 4096
_SMU_SERIAL_BYTES = 8
_SHORTEST_TELLING_SPELLING = 8
_PATTERN_BYTES = (4 << 20) + 37
_DOCTOR_TIMEOUT_SECONDS = 600


def _gpu(telemetry: DeviceTelemetry) -> "GpuTelemetry":
    assert telemetry.gpu is not None, telemetry.gpu_unavailable_reason
    return telemetry.gpu


def _known(reading: _Reading | None) -> _Reading:
    """Return a reading the AMD card always gives; fail the test if it is missing."""
    assert reading is not None, "the AMD card gave no value for a reading it always gives"
    return reading


def _amd(telemetry: DeviceTelemetry) -> "AmdSmuMetrics":
    gpu = _gpu(telemetry)
    assert gpu.vendor is GpuVendor.AMD
    assert gpu.amd is not None
    return gpu.amd


def _settled_idle(context: MemoryContext) -> DeviceTelemetry:
    """Wait for the SMU's averages to forget whatever ran before this test."""
    deadline = time.monotonic() + _IDLE_SETTLE_SECONDS
    while True:
        telemetry = context.read_telemetry()
        if _known(_gpu(telemetry).utilization_percent) <= _IDLE_BUSY_PERCENT:
            return telemetry
        assert time.monotonic() < deadline, (
            f"GPU still {_known(_gpu(telemetry).utilization_percent)}% busy after "
            f"{_IDLE_SETTLE_SECONDS:.0f} s with no work queued"
        )
        time.sleep(0.25)


def test_dock_and_link_readings_are_consistent_with_themselves() -> None:
    with MemoryContext.open(timeout=30.0, high_performance=False) as context:
        telemetry = context.read_telemetry()
        dock = telemetry.dock
        fabric = dock.fabric

        assert dock.usb is not None
        assert dock.usb.usb_speed.is_superspeed, dock.usb.usb_speed.label
        assert (dock.bridge is None) == (dock.bridge_unavailable_reason is not None)
        if dock.bridge is not None:
            assert dock.bridge.link_up

        assert fabric.slot_state is SlotState.ENDPOINT_PRESENT
        assert len(fabric.hops) >= 2
        assert all(hop.is_bridge for hop in fabric.hops[:-1])
        assert not fabric.hops[-1].is_bridge
        slot, endpoint = fabric.slot_link, fabric.endpoint_link
        assert slot is not None
        assert endpoint is not None
        for link in (slot, endpoint):
            assert 1 <= link.current_speed <= link.max_speed
            assert link.current_width in _PCIE_WIDTHS
            assert link.current_width <= link.max_width
        # The slot is the narrowest part of the path: the card's own link is never slower.
        assert slot.current_speed <= endpoint.current_speed
        assert slot.current_width <= endpoint.current_width
        # The cheap reads taken at open agree with the full walk.
        retrained = (
            "the link read at open differs from the full walk a few milliseconds later: "
            "either the two readers disagree, or the link retrained in between"
        )
        assert context.pci_link_health == slot, retrained
        assert context.pci_endpoint_link_health == endpoint, retrained

        findings = assess_telemetry(telemetry)
        # Logged link errors may predate this test, so they are shown and not failed on.
        errors = [
            finding
            for finding in findings
            if finding.severity is FindingSeverity.ERROR
            and finding.code is not TelemetryFindingCode.PCI_LINK_ERRORS
        ]
        assert errors == []
        print(f"telemetry: {telemetry.summary()}")  # noqa: T201 - the reading is the output
        for finding in findings:
            print(f"  {finding.severity.value}: {finding.summary}")  # noqa: T201


def _active_flags(telemetry: DeviceTelemetry) -> list[tuple[str, int, int]]:
    return [
        (str(hop.bdf), hop.aer.uncorrectable_active, hop.aer.correctable_active)
        for hop in telemetry.dock.fabric.hops
        if hop.aer is not None and hop.aer.has_active_errors
    ]


def test_clearing_link_errors_returns_what_it_cleared_and_leaves_none_active() -> None:
    with MemoryContext.open(timeout=30.0, high_performance=False) as context:
        before = context.read_telemetry()
        reporting = [str(hop.bdf) for hop in before.dock.fabric.hops if hop.aer is not None]
        assert reporting, "no function on the path exposes Advanced Error Reporting"

        # A link that logs an error in the instant between a clear and the next read is
        # allowed a retry; one that does so every time is logging errors continuously.
        for _ in range(_CLEAR_ATTEMPTS):
            cleared = context.clear_aer_errors()
            after = context.read_telemetry()
            assert [str(hop.bdf) for hop in cleared.fabric.hops if hop.aer is not None] == reporting
            print(  # noqa: T201 - what the clear erased is the output
                f"cleared: {[(str(hop.bdf), hop.aer.uncorrectable_active, hop.aer.correctable_active) for hop in cleared.fabric.hops if hop.aer is not None and hop.aer.has_active_errors]}"  # noqa: E501
            )
            if not _active_flags(after):
                break
        else:
            pytest.fail(f"link errors re-latch after every clear: {_active_flags(after)}")

        # Acknowledging the flags changed nothing about the link itself.
        assert after.dock.fabric.slot_state is SlotState.ENDPOINT_PRESENT
        assert after.dock.fabric.slot_link == before.dock.fabric.slot_link
        assert after.gpu is not None, after.gpu_unavailable_reason


def test_a_table_pointer_left_elsewhere_is_brought_back_before_the_smu_writes() -> None:
    with MemoryContext.open(timeout=30.0, high_performance=False) as context:
        session, discovery, bars = context._session, context._discovery, context._bars
        size = amd_smu.AMD_SMU_METRICS_TABLE_SIZE
        vram = get_mmio_region(session, bars, 0)
        buffer = context.allocate(_STRAY_PAGE_BYTES)
        try:
            stray_page = context._allocations[buffer].physical_address
            marker = bytes(index % 251 + 1 for index in range(size))
            vram.write(stray_page, marker)
            mmio, mp1 = amd_smu._mailbox(session, discovery, bars, 1.0)
            mc_base = read_mc_base(session, discovery, bars=bars)
            amd_smu._point_table(mmio, mp1, mc_base + stray_page, 1.0)

            first = _amd(context.read_telemetry())
            second = _amd(context.read_telemetry())

            # The first read re-aimed the SMU before asking for a table, so the stray page
            # was never written and both tables came from the boot page.
            assert vram.read(stray_page, size) == marker
            boot_page = vram.read(amd_smu.AMD_SMU_BOOT_TABLE_PHYSICAL_ADDRESS, size)
            assert boot_page == second.raw
            assert first.raw != second.raw
        finally:
            context.free(buffer)


def test_load_reads_above_idle_and_values_are_in_range() -> None:
    generator = torch.Generator().manual_seed(0x7E1E)
    left = torch.randn(_MATMUL_SIZE, _MATMUL_SIZE, generator=generator).to(torch.bfloat16)
    right = torch.randn(_MATMUL_SIZE, _MATMUL_SIZE, generator=generator).to(torch.bfloat16)
    with MemoryContext.open(timeout=60.0) as context:
        register_device(context)
        idle = _settled_idle(context)
        device_left = left.to("chestnut")
        device_right = right.to("chestnut")
        context.synchronize()

        product = device_left
        for _ in range(_BURSTS - 1):
            for _ in range(_MATMULS_PER_BURST):
                product = device_left @ device_right
            context.synchronize()
        for _ in range(_MATMULS_PER_BURST):
            product = device_left @ device_right
        # Read while the last burst is still running: telemetry must not wait for it.
        counters_before_read = context.stream_counters()
        midflight = context.read_telemetry()
        read_cost = context.stream_counters().diff(counters_before_read)
        burst_still_running = not context.query()
        context.synchronize()
        finished = context.read_telemetry()
        del product, device_left, device_right

    assert burst_still_running, (
        "the burst finished before the read returned, so this run cannot show that a read "
        "does not wait for queued work; raise _MATMULS_PER_BURST"
    )
    assert read_cost.launches == 0
    assert read_cost.host_flushes == 0
    assert read_cost.sync_waits == {}

    idle_gpu = _gpu(idle)
    loaded = (_gpu(midflight), _gpu(finished))
    print(  # noqa: T201 - the measurement is this test's output
        f"idle: {idle.summary()}\nmid-flight: {midflight.summary()}\nfinished: {finished.summary()}"
    )
    for gpu in (idle_gpu, *loaded):
        assert 0.0 < _known(gpu.temperature_c) < _MAX_PLAUSIBLE_C
        assert 0.0 < _known(gpu.hotspot_temperature_c) < _MAX_PLAUSIBLE_C
        assert 0.0 < _known(gpu.memory_temperature_c) < _MAX_PLAUSIBLE_C
        assert 0 <= _known(gpu.utilization_percent) <= 100
        assert 0 <= _known(gpu.memory_utilization_percent) <= 100
        assert 0 <= _known(gpu.fan_percent) <= 100
        assert _known(gpu.power_limit_w) > 0.0
        assert 0.0 < _known(gpu.power_w) <= _known(gpu.power_limit_w) * _POWER_LIMIT_OVERSHOOT
        assert _known(gpu.clock_mhz) > 0
    assert (
        max(_known(gpu.power_w) for gpu in loaded)
        >= _known(idle_gpu.power_w) + _LOAD_POWER_MARGIN_W
    )
    assert (
        max(_known(gpu.utilization_percent) for gpu in loaded)
        >= _known(idle_gpu.utilization_percent) + _LOAD_BUSY_MARGIN_PERCENT
    )
    assert (
        max(_known(gpu.clock_mhz) for gpu in loaded)
        >= _known(idle_gpu.clock_mhz) + _LOAD_CLOCK_MARGIN_MHZ
    )
    assert max(_known(gpu.memory_utilization_percent) for gpu in loaded) > (
        _known(idle_gpu.memory_utilization_percent)
    )


def test_reads_are_fresh_cheap_and_leave_tensors_and_the_stream_alone() -> None:
    generator = torch.Generator().manual_seed(0x5AFE)
    source = torch.randint(0, 256, (_PATTERN_BYTES,), generator=generator, dtype=torch.uint8)
    with MemoryContext.open(timeout=30.0, high_performance=False) as context:
        register_device(context)
        # The context's first read also walks the path, asks the SMU which table layout it
        # speaks and takes a page for the table; later reads reuse all three.
        counters_at_open = context.stream_counters()
        started = time.perf_counter()
        empty = context.read_telemetry()
        first_seconds = time.perf_counter() - started
        first_cost = context.stream_counters().diff(counters_at_open)

        device_tensor = source.to("chestnut")
        context.synchronize()
        counters_before = context.stream_counters()
        repeat_seconds = []
        snapshots = []
        for _ in range(_REPEAT_READS):
            started = time.perf_counter()
            snapshots.append(context.read_telemetry())
            repeat_seconds.append(time.perf_counter() - started)
        repeat_cost = context.stream_counters().diff(counters_before)

        # The SMU wrote a fresh table for every read; a stale page would repeat bytes.
        raw_tables = [_amd(telemetry).raw for telemetry in (empty, *snapshots)]
        assert len(set(raw_tables)) == len(raw_tables)
        # Reading sensors launches nothing, flushes nothing and waits for nothing.
        for cost in (first_cost, repeat_cost):
            assert cost.launches == 0
            assert cost.host_flushes == 0
            assert cost.sync_waits == {}
        # The SMU's page and the tensor's pages are different memory.
        assert torch.equal(device_tensor.cpu(), source)
        loaded = snapshots[0]
        assert loaded.vram_total_bytes == empty.vram_total_bytes > 0
        assert loaded.vram_allocated_bytes >= empty.vram_allocated_bytes + _PATTERN_BYTES
        assert loaded.vram_allocated_bytes + loaded.vram_cached_bytes <= loaded.vram_total_bytes
        del device_tensor
        print(  # noqa: T201 - the measurement is this test's output
            f"telemetry read cost: first {first_seconds * 1e3:.2f} ms "
            f"(memory reads/writes {first_cost.usb_reads}/{first_cost.usb_writes}), "
            f"repeat median {statistics.median(repeat_seconds) * 1e3:.2f} ms "
            f"max {max(repeat_seconds) * 1e3:.2f} ms "
            f"(memory reads/writes per read {repeat_cost.usb_reads / _REPEAT_READS:.1f}/"
            f"{repeat_cost.usb_writes / _REPEAT_READS:.1f}) over {_REPEAT_READS} reads"
        )


def test_torch_getters_use_torch_cuda_units_and_agree_with_the_snapshot() -> None:
    with MemoryContext.open(timeout=30.0, high_performance=False) as context:
        register_device(context)
        _settled_idle(context)
        backend = getattr(torch, "chestnut")  # noqa: B009 - plugin module
        snapshot = backend.telemetry()
        assert isinstance(snapshot, DeviceTelemetry)
        gpu = _gpu(snapshot)

        temperature = backend.temperature()
        power_draw = backend.power_draw()
        utilization = backend.utilization()
        memory_usage = backend.memory_usage()
        clock_rate = backend.clock_rate()

    for reading in (temperature, power_draw, utilization, memory_usage, clock_rate):
        assert type(reading) is int
    # Separate reads a few milliseconds apart, so they agree to within sensor drift. The
    # slack is far below a factor of 1000, which is what a watts/milliwatts mix-up costs.
    assert abs(temperature - _known(gpu.hotspot_temperature_c)) <= _GETTER_TEMPERATURE_SLACK_C
    assert abs(power_draw / 1000 - _known(gpu.power_w)) <= _GETTER_POWER_SLACK_W
    assert power_draw >= 1000
    assert 0 <= utilization <= 100
    assert 0 <= memory_usage <= 100
    assert clock_rate > 0


def _card_serial_spellings() -> tuple[str, ...]:
    """Read the card's serial number from the device and return the ways it could be printed.

    It is read here and never written down: no file in the repository may contain it.
    """
    with MemoryContext.open(timeout=30.0, high_performance=False) as context:
        serial = _amd(context.read_telemetry()).raw[-_SMU_SERIAL_BYTES:]
    numbers = (int.from_bytes(serial, "little"), int.from_bytes(serial, "big"))
    spellings = {serial.hex(), serial[::-1].hex()}
    for number in numbers:
        spellings.update((str(number), f"{number:x}", f"{number:X}"))
    # A serial that is mostly zeros would spell out strings found in any report.
    return tuple(
        sorted(spelling for spelling in spellings if len(spelling) >= _SHORTEST_TELLING_SPELLING)
    )


def _doctor(*flags: str, forbidden: tuple[str, ...]) -> dict[str, object]:
    completed = subprocess.run(  # noqa: S603 - fixed interpreter and module
        [sys.executable, "-m", "chestnut_runtime", *flags, "--json"],
        capture_output=True,
        text=True,
        timeout=_DOCTOR_TIMEOUT_SECONDS,
        check=False,
    )
    assert completed.returncode == 0, (
        f"chestnut-doctor {' '.join(flags)} exited {completed.returncode}:\n"
        f"{completed.stdout}\n{completed.stderr}"
    )
    # The raw SMU table carries the card's serial number and must never be printed.
    assert '"raw"' not in completed.stdout
    output = completed.stdout + completed.stderr
    assert not [spelling for spelling in forbidden if spelling in output]
    report: object = json.loads(completed.stdout)
    assert isinstance(report, dict)
    return {str(key): value for key, value in report.items()}


def _check_doctor_telemetry(report: dict[str, object], *, smoked: bool) -> None:
    assert report["ok"] is True
    telemetry = report["telemetry"]
    assert isinstance(telemetry, dict)
    assert telemetry["status"] in {"ok", "warn"}
    assert telemetry["summary"]
    readings = telemetry["readings"]
    assert isinstance(readings, dict)
    assert readings["gpu"] is not None, readings["gpu_unavailable_reason"]
    assert readings["gpu_read_failed"] is False
    assert readings["dock"]["fabric"]["slot_state"] == SlotState.ENDPOINT_PRESENT.value
    assert (report["smoke"] is not None) == smoked
    # Only the smoke run clears the latched flags, and it says so.
    assert telemetry["link_errors_cleared"] is smoked
    assert isinstance(telemetry["link_errors_before_clear"], list)
    if smoked:
        smoke = report["smoke"]
        assert isinstance(smoke, dict)
        assert smoke["ok"] is True
        assert smoke["telemetry_summary"] == telemetry["summary"]
    label = "--smoke --telemetry" if smoked else "--telemetry"
    print(f"doctor {label}: {telemetry['summary']}")  # noqa: T201
    for finding in (*telemetry["link_errors_before_clear"], *telemetry["findings"]):
        print(f"  {finding['severity']}: {finding['summary']}")  # noqa: T201


def test_doctor_reports_telemetry_as_json_and_never_prints_the_card_serial() -> None:
    forbidden = _card_serial_spellings()
    assert forbidden, "the card reports no serial number to look for"

    # The smoke run goes first because it clears the latched flags. The plain reading that
    # follows then exits 0 unless an uncorrectable error arrives in the seconds between.
    _check_doctor_telemetry(_doctor("--smoke", "--telemetry", forbidden=forbidden), smoked=True)
    _check_doctor_telemetry(_doctor("--telemetry", forbidden=forbidden), smoked=False)
