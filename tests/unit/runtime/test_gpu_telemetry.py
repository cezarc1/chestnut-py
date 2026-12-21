import json
from dataclasses import FrozenInstanceError, replace

import pytest

from chestnut_pci.pci import PciLinkHealth
from chestnut_pci.telemetry import (
    SlotState,
)
from chestnut_pci.usb import UsbLinkSpeed
from chestnut_runtime.gpu_telemetry import (
    POWER_LIMIT_FRACTION,
    FindingSeverity,
    GpuTelemetry,
    GpuVendor,
    TelemetryFinding,
    TelemetryFindingCode,
    amd_smu_to_gpu_telemetry,
    assess_dock_telemetry,
    assess_telemetry,
)
from tests.unit.runtime.telemetry_samples import (
    ADVISORY_NON_FATAL,
    BAD_TLP,
    COMPLETION_TIMEOUT,
    CRAWLING_SLOT,
    FULL_SLOT,
    GIB,
    REPLAY_TIMER_TIMEOUT,
    RIG_SLOT,
    sample_aer,
    sample_device,
    sample_dock,
    sample_metrics,
)


def _codes(findings: tuple[TelemetryFinding, ...]) -> list[TelemetryFindingCode]:
    return [finding.code for finding in findings]


def _with_power(power_w: int, limit_w: int) -> GpuTelemetry:
    gpu = amd_smu_to_gpu_telemetry(sample_metrics("load"))
    return replace(gpu, power_w=float(power_w), power_limit_w=float(limit_w))


def test_smu_metrics_map_onto_the_vendor_neutral_core() -> None:
    metrics = sample_metrics("load")

    gpu = amd_smu_to_gpu_telemetry(metrics)

    assert gpu == GpuTelemetry(
        power_w=131.0,
        power_limit_w=132.0,
        temperature_c=45.0,
        hotspot_temperature_c=63.0,
        memory_temperature_c=63.0,
        utilization_percent=93,
        memory_utilization_percent=38,
        clock_mhz=2421,
        memory_clock_mhz=1739,
        fan_percent=14,
        fan_rpm=237,
        vendor=GpuVendor.AMD,
        amd=metrics,
    )
    assert gpu.amd is metrics


def test_the_vendor_table_is_optional_and_the_vendor_is_always_named() -> None:
    gpu = amd_smu_to_gpu_telemetry(sample_metrics("idle"))
    assert gpu.to_dict()["vendor"] == "amd"
    assert gpu.to_dict()["amd"] == sample_metrics("idle").to_dict()

    # A card of another vendor carries no AMD table. Everything that judges or prints a
    # reading works from the shared readings alone.
    bare = replace(gpu, amd=None)
    assert bare.to_dict()["amd"] is None
    assert bare.to_dict()["power_w"] == gpu.power_w
    device = sample_device(gpu=bare)
    assert assess_telemetry(device) == assess_telemetry(sample_device(gpu=gpu))
    assert device.summary() == sample_device(gpu=gpu).summary()


def test_healthy_idle_device_has_no_findings() -> None:
    assert assess_telemetry(sample_device()) == ()
    assert assess_dock_telemetry(sample_dock()) == ()


def test_usb2_fallback_is_a_warning_and_unknown_speed_is_silent() -> None:
    (finding,) = assess_dock_telemetry(sample_dock(usb_speed=UsbLinkSpeed.HIGH_480M))

    assert finding.code is TelemetryFindingCode.USB_NOT_SUPERSPEED
    assert finding.severity is FindingSeverity.WARNING
    assert "480" in finding.summary
    assert finding.remedy
    assert assess_dock_telemetry(sample_dock(usb_speed=UsbLinkSpeed.UNKNOWN)) == ()
    assert assess_dock_telemetry(sample_dock(usb_speed=UsbLinkSpeed.SUPER_5G)) == ()
    assert assess_dock_telemetry(sample_dock(anonymous=True)) == ()


def test_downgraded_slot_that_still_outruns_usb_is_only_a_note() -> None:
    # Gen3 x2 carries about 15.8 Gb/s; a 5 Gbps USB link in front of it carries 4.
    (finding,) = assess_dock_telemetry(
        sample_dock(slot_link=RIG_SLOT, usb_speed=UsbLinkSpeed.SUPER_5G),
    )

    assert finding.code is TelemetryFindingCode.SLOT_LINK_DOWNGRADED
    assert finding.severity is FindingSeverity.INFO
    assert "x2" in finding.summary
    assert "x4" in finding.summary
    assert "still faster than the 4.0 Gbps USB link" in finding.summary


def test_a_usb_speed_that_may_be_10_or_20_gbps_is_not_judged_as_either() -> None:
    # 15.8 Gb/s outruns a 10 Gbps USB link (9.7) but not a 20 Gbps one (19.4). The host
    # reports one code for both, so the verdict says what it does not know.
    (finding,) = assess_dock_telemetry(
        sample_dock(slot_link=RIG_SLOT, usb_speed=UsbLinkSpeed.SUPER_PLUS_10G_20G),
    )

    assert finding.code is TelemetryFindingCode.SLOT_LINK_DOWNGRADED
    assert finding.severity is FindingSeverity.INFO
    assert "still faster" not in finding.summary
    assert "9.7" in finding.summary
    assert "19.4" in finding.summary
    assert "does not report which" in finding.summary


def test_an_ambiguous_usb_speed_still_gives_a_firm_verdict_when_both_readings_agree() -> None:
    # Gen1 x1 (2 Gb/s) is slower than either; Gen4 x4 of x8 (63 Gb/s) is faster than either.
    (slow,) = assess_dock_telemetry(sample_dock(slot_link=CRAWLING_SLOT))
    wide = PciLinkHealth(current_speed=4, max_speed=4, current_width=4, max_width=8)
    (fast,) = assess_dock_telemetry(sample_dock(slot_link=wide))

    assert slow.severity is FindingSeverity.WARNING
    assert fast.severity is FindingSeverity.INFO
    assert "still faster than the 19.4 Gbps USB link" in fast.summary


def test_downgraded_slot_slower_than_usb_is_a_warning() -> None:
    # Gen1 x1 carries 2 Gb/s, well under the USB link.
    (finding,) = assess_dock_telemetry(sample_dock(slot_link=CRAWLING_SLOT))

    assert finding.code is TelemetryFindingCode.SLOT_LINK_DOWNGRADED
    assert finding.severity is FindingSeverity.WARNING
    assert "Gen1" in finding.summary
    assert "Gen3" in finding.summary


def test_the_same_slot_link_is_the_bottleneck_behind_a_20_gbps_usb_link() -> None:
    # 15.8 Gb/s outruns a 10 Gbps USB link but not a 20 Gbps one, which carries 19.4 Gb/s.
    (finding,) = assess_dock_telemetry(
        sample_dock(slot_link=RIG_SLOT, usb_speed=UsbLinkSpeed.SUPER_PLUS_X2_20G),
    )

    assert finding.code is TelemetryFindingCode.SLOT_LINK_DOWNGRADED
    assert finding.severity is FindingSeverity.WARNING
    assert finding.remedy


def test_bottleneck_comparison_uses_data_rate_not_line_rate() -> None:
    # Gen1 x4 is 10 GT/s on the wire but 8 Gb/s of data after 8b/10b encoding, which is
    # less than the 9.7 Gb/s a 10 Gbps USB link carries. Comparing line rates would miss it.
    gen1_x4 = PciLinkHealth(current_speed=1, max_speed=3, current_width=4, max_width=4)

    (finding,) = assess_dock_telemetry(sample_dock(slot_link=gen1_x4))

    assert finding.severity is FindingSeverity.WARNING
    # Against 5 Gbps USB (4 Gb/s of data) the same slot link is not the limit.
    (note,) = assess_dock_telemetry(sample_dock(slot_link=gen1_x4, usb_speed=UsbLinkSpeed.SUPER_5G))
    assert note.severity is FindingSeverity.INFO
    assert "8.0 Gbps" in note.summary
    assert "4.0 Gbps" in note.summary


@pytest.mark.parametrize(
    ("usb_speed", "anonymous"),
    [(UsbLinkSpeed.UNKNOWN, False), (UsbLinkSpeed.SUPER_PLUS_10G_20G, True)],
)
def test_downgraded_slot_with_no_usb_speed_to_compare_is_a_warning(
    usb_speed: UsbLinkSpeed,
    anonymous: bool,
) -> None:
    (finding,) = assess_dock_telemetry(
        sample_dock(slot_link=RIG_SLOT, usb_speed=usb_speed, anonymous=anonymous),
    )

    assert finding.code is TelemetryFindingCode.SLOT_LINK_DOWNGRADED
    assert finding.severity is FindingSeverity.WARNING


def test_downgraded_slot_behind_a_slow_usb_link_is_a_note_beside_the_usb_warning() -> None:
    findings = assess_dock_telemetry(
        sample_dock(slot_link=CRAWLING_SLOT, usb_speed=UsbLinkSpeed.HIGH_480M),
    )

    assert _codes(findings) == [
        TelemetryFindingCode.USB_NOT_SUPERSPEED,
        TelemetryFindingCode.SLOT_LINK_DOWNGRADED,
    ]
    assert [finding.severity for finding in findings] == [
        FindingSeverity.WARNING,
        FindingSeverity.INFO,
    ]


@pytest.mark.parametrize(
    ("state", "code", "severity"),
    [
        (SlotState.LINK_DOWN, TelemetryFindingCode.SLOT_LINK_DOWN, FindingSeverity.ERROR),
        (SlotState.NO_ENDPOINT, TelemetryFindingCode.SLOT_EMPTY, FindingSeverity.ERROR),
        (SlotState.UNKNOWN, TelemetryFindingCode.SLOT_NOT_ENUMERATED, FindingSeverity.INFO),
    ],
)
def test_slot_states_without_a_card_each_get_their_own_finding(
    state: SlotState,
    code: TelemetryFindingCode,
    severity: FindingSeverity,
) -> None:
    (finding,) = assess_dock_telemetry(sample_dock(slot_state=state, slot_link=None))

    assert finding.code is code
    assert finding.severity is severity


def test_bridge_link_not_in_l0_is_an_error() -> None:
    (finding,) = assess_dock_telemetry(sample_dock(bridge_ltssm=0x10))

    assert finding.code is TelemetryFindingCode.BRIDGE_LINK_DOWN
    assert finding.severity is FindingSeverity.ERROR
    assert "0x10" in finding.summary
    assert assess_dock_telemetry(sample_dock(bridge_ltssm=None)) == ()


def test_active_correctable_errors_warn_and_name_the_hop_and_the_flags() -> None:
    (finding,) = assess_dock_telemetry(
        sample_dock(slot_aer=sample_aer(correctable=BAD_TLP | REPLAY_TIMER_TIMEOUT)),
    )

    assert finding.code is TelemetryFindingCode.PCI_LINK_ERRORS
    assert finding.severity is FindingSeverity.WARNING
    assert "0000:01:00.0" in finding.summary
    assert "Bad TLP" in finding.summary
    assert "Replay Timer Timeout" in finding.summary


def test_masked_correctable_flags_are_not_reported() -> None:
    dock = sample_dock(slot_aer=sample_aer(correctable=ADVISORY_NON_FATAL, correctable_mask=0xE000))

    assert assess_dock_telemetry(dock) == ()


def test_uncorrectable_errors_are_an_error() -> None:
    (finding,) = assess_dock_telemetry(
        sample_dock(slot_aer=sample_aer(uncorrectable=COMPLETION_TIMEOUT, correctable=BAD_TLP)),
    )

    assert finding.code is TelemetryFindingCode.PCI_LINK_ERRORS
    assert finding.severity is FindingSeverity.ERROR
    assert "Completion Timeout" in finding.summary
    assert "Bad TLP" in finding.summary


@pytest.mark.parametrize(
    ("power_w", "limit_w", "limited"),
    [
        (131, 132, True),
        (132, 132, True),
        (140, 132, True),
        (126, 132, True),
        (125, 132, False),
        (17, 132, False),
        (131, 0, False),
    ],
)
def test_power_limit_note_starts_at_the_documented_fraction(
    power_w: int,
    limit_w: int,
    limited: bool,
) -> None:
    findings = assess_telemetry(sample_device(gpu=_with_power(power_w, limit_w)))

    assert POWER_LIMIT_FRACTION == 0.95
    if limited:
        (finding,) = findings
        assert finding.code is TelemetryFindingCode.POWER_LIMITED
        assert finding.severity is FindingSeverity.INFO
        assert f"{power_w} W" in finding.summary
        assert f"{limit_w} W" in finding.summary
    else:
        assert findings == ()


def test_undecoded_gpu_metrics_are_stated_not_hidden() -> None:
    reason = "AMD SMU driver interface 0x2E has no verified metrics layout"

    (finding,) = assess_telemetry(sample_device(gpu_unavailable_reason=reason))

    assert finding.code is TelemetryFindingCode.GPU_METRICS_UNAVAILABLE
    assert finding.severity is FindingSeverity.INFO
    assert reason in finding.summary


def test_a_metrics_read_that_failed_is_a_warning_with_a_remedy() -> None:
    reason = "SMU metrics read failed: AMD SMU message 0x12 timed out"
    device = sample_device(gpu_unavailable_reason=reason, gpu_read_failed=True)

    (finding,) = assess_telemetry(device)

    # A card that cannot be decoded is a fact about it; a card that stops answering is a fault.
    assert finding.code is TelemetryFindingCode.GPU_METRICS_UNAVAILABLE
    assert finding.severity is FindingSeverity.WARNING
    assert reason in finding.summary
    assert finding.remedy is not None
    assert "--recover" in finding.remedy
    assert device.to_dict()["gpu_read_failed"] is True
    assert sample_device().to_dict()["gpu_read_failed"] is False


def test_findings_keep_dock_order_then_gpu_and_serialise() -> None:
    dock = sample_dock(
        usb_speed=UsbLinkSpeed.HIGH_480M,
        slot_link=RIG_SLOT,
        slot_aer=sample_aer(correctable=BAD_TLP),
    )
    device = sample_device(dock, gpu=_with_power(131, 132))

    findings = assess_telemetry(device)

    assert _codes(findings) == [
        TelemetryFindingCode.USB_NOT_SUPERSPEED,
        TelemetryFindingCode.SLOT_LINK_DOWNGRADED,
        TelemetryFindingCode.PCI_LINK_ERRORS,
        TelemetryFindingCode.POWER_LIMITED,
    ]
    assert findings[:3] == assess_dock_telemetry(dock)
    payload = json.loads(json.dumps([finding.to_dict() for finding in findings]))
    assert payload[0] == {
        "code": "usb_not_superspeed",
        "severity": "warning",
        "summary": findings[0].summary,
        "remedy": findings[0].remedy,
    }


def test_device_telemetry_serialises_without_the_raw_table() -> None:
    device = sample_device(gpu=amd_smu_to_gpu_telemetry(sample_metrics("load")))

    payload = json.loads(json.dumps(device.to_dict()))

    assert payload["vram_total_bytes"] == 16 * GIB
    assert payload["vram_allocated_bytes"] == GIB
    assert payload["vram_cached_bytes"] == GIB // 2
    assert payload["gpu"]["power_w"] == 131.0
    assert payload["gpu"]["amd"]["socket_power_w"] == 131
    assert "raw" not in payload["gpu"]["amd"]
    assert payload["gpu_unavailable_reason"] is None
    assert payload["dock"]["fabric"]["slot_state"] == "endpoint_present"
    assert not hasattr(device, "__dict__")
    with pytest.raises(FrozenInstanceError):
        setattr(device, "gpu", None)  # noqa: B010

    absent = json.loads(json.dumps(sample_device(gpu_unavailable_reason="unsupported").to_dict()))
    assert absent["gpu"] is None
    assert absent["gpu_unavailable_reason"] == "unsupported"


def test_summary_is_one_line_from_the_cable_to_the_card() -> None:
    idle = sample_device()
    assert idle.summary() == (
        "USB SuperSpeedPlus 10/20 Gbps | slot Gen3 x4 | "
        "GPU 7 W of 132 W, 42 C hotspot, 2% busy, 30 MHz | VRAM 1.0 of 16.0 GiB allocated"
    )

    load = sample_device(
        sample_dock(slot_link=RIG_SLOT), gpu=amd_smu_to_gpu_telemetry(sample_metrics("load"))
    )
    assert load.summary() == (
        "USB SuperSpeedPlus 10/20 Gbps | slot Gen3 x2 of Gen3 x4 | "
        "GPU 131 W of 132 W, 63 C hotspot, 93% busy, 2421 MHz | VRAM 1.0 of 16.0 GiB allocated"
    )
    assert "\n" not in load.summary()


@pytest.mark.parametrize(
    ("slot_state", "slot_link", "expected"),
    [
        (SlotState.LINK_DOWN, None, "slot link down"),
        (SlotState.NO_ENDPOINT, FULL_SLOT, "slot empty"),
        (SlotState.UNKNOWN, None, "slot not enumerated"),
        (SlotState.ENDPOINT_PRESENT, None, "slot link unreadable"),
    ],
)
def test_summary_names_the_slot_state_when_there_is_no_link_to_describe(
    slot_state: SlotState,
    slot_link: PciLinkHealth | None,
    expected: str,
) -> None:
    telemetry = sample_device(
        sample_dock(slot_state=slot_state, slot_link=slot_link),
        gpu_unavailable_reason="no card answered",
    )

    assert telemetry.summary() == (
        f"USB SuperSpeedPlus 10/20 Gbps | {expected} | GPU metrics unavailable | "
        "VRAM 1.0 of 16.0 GiB allocated"
    )


def test_summary_leaves_out_a_usb_link_it_was_not_told_about() -> None:
    assert sample_device(sample_dock(anonymous=True)).summary().startswith("slot Gen3 x4 | GPU 7 W")
    slow = sample_device(sample_dock(usb_speed=UsbLinkSpeed.HIGH_480M))
    assert slow.summary().startswith("USB High Speed 480 Mbps (USB 2.0) | slot")


def test_summary_of_a_dock_read_without_a_card_has_no_memory_to_describe() -> None:
    dock_only = replace(
        sample_device(
            sample_dock(slot_state=SlotState.LINK_DOWN, slot_link=None),
            gpu_unavailable_reason="no card answered",
        ),
        vram_total_bytes=0,
        vram_allocated_bytes=0,
        vram_cached_bytes=0,
    )

    assert dock_only.summary() == (
        "USB SuperSpeedPlus 10/20 Gbps | slot link down | GPU metrics unavailable"
    )


def _nvidia(**changes: object) -> GpuTelemetry:
    """Return an RTX 4090 at idle as its firmware's page gives it: no fan, no hotspot."""
    gpu = GpuTelemetry(
        power_w=52.0,
        power_limit_w=450.0,
        temperature_c=33.0,
        hotspot_temperature_c=None,
        memory_temperature_c=None,
        utilization_percent=0,
        memory_utilization_percent=0,
        clock_mhz=2520,
        memory_clock_mhz=10501,
        fan_percent=None,
        fan_rpm=None,
        vendor=GpuVendor.NVIDIA,
    )
    return replace(gpu, **changes)


def test_a_reading_a_card_does_not_give_is_none_and_stays_none() -> None:
    assert GpuVendor.NVIDIA.value == "nvidia"
    payload = json.loads(json.dumps(sample_device(gpu=_nvidia()).to_dict()))["gpu"]

    assert payload["vendor"] == "nvidia"
    assert payload["fan_percent"] is None
    assert payload["fan_rpm"] is None
    assert payload["hotspot_temperature_c"] is None
    assert payload["power_w"] == 52.0
    assert payload["amd"] is None


def test_the_amd_payload_has_no_key_for_another_vendor() -> None:
    gpu = amd_smu_to_gpu_telemetry(sample_metrics("idle"))
    assert list(gpu.to_dict()) == [
        "vendor",
        "power_w",
        "power_limit_w",
        "temperature_c",
        "hotspot_temperature_c",
        "memory_temperature_c",
        "utilization_percent",
        "memory_utilization_percent",
        "clock_mhz",
        "memory_clock_mhz",
        "fan_percent",
        "fan_rpm",
        "amd",
    ]


def test_the_summary_says_na_for_a_missing_reading_and_uses_the_edge_without_a_hotspot() -> None:
    assert sample_device(gpu=_nvidia()).summary() == (
        "USB SuperSpeedPlus 10/20 Gbps | slot Gen3 x4 | "
        "GPU 52 W of 450 W, 33 C, 0% busy, 2520 MHz | VRAM 1.0 of 16.0 GiB allocated"
    )
    blank = _nvidia(
        power_w=None,
        power_limit_w=None,
        temperature_c=None,
        utilization_percent=None,
        clock_mhz=None,
    )
    assert "GPU N/A of N/A, N/A, N/A busy, N/A |" in sample_device(gpu=blank).summary()


@pytest.mark.parametrize(("power_w", "limit_w"), [(None, 450.0), (449.0, None), (None, None)])
def test_a_power_reading_that_is_missing_never_reads_as_power_limited(
    power_w: float | None, limit_w: float | None
) -> None:
    gpu = _nvidia(power_w=power_w, power_limit_w=limit_w)
    assert assess_telemetry(sample_device(gpu=gpu)) == ()
