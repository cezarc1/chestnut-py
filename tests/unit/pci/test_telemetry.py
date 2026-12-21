import json
from dataclasses import FrozenInstanceError
from typing import TYPE_CHECKING

import pytest

from chestnut_pci import PciIdentity
from chestnut_pci.pci import PciBarInfo, PciBdf, PciEndpoint, PciLinkHealth
from chestnut_pci.telemetry import (
    _AER_CORRECTABLE_NAMES,
    _AER_UNCORRECTABLE_NAMES,
    VERIFIED_ASM24_FIRMWARE_BUILDS,
    Asm24BridgeTelemetry,
    ChestnutDockTelemetry,
    PciAerCorrectable,
    PciAerStatus,
    PciAerUncorrectable,
    PciePortType,
    PciFabricTelemetry,
    RebarBarSize,
    SlotState,
    clear_pci_aer_errors,
    read_asm24_bridge_telemetry,
    read_chestnut_dock_telemetry,
    read_pci_aer_status,
    read_pci_fabric_telemetry,
    read_pci_slot_link_health,
    scan_pci_fabric,
)
from chestnut_pci.usb import UsbDeviceInfo, UsbLinkSpeed
from tests.unit.pci.fabric_sim import (
    ADVISORY_NON_FATAL,
    AER_CAP,
    AMD_BRIDGES,
    AMD_ENDPOINT,
    AMD_VENDOR,
    ASM_DEVICE,
    ASM_VENDOR,
    PCIE_CAP,
    PORT_DOWNSTREAM,
    PORT_ENDPOINT,
    PORT_UPSTREAM,
    SimConfigFabric,
    add_hop,
    amd_five_hop_fabric,
    direct_three_hop_fabric,
    put,
)

_BAD_TLP = 0x40
_REPLAY_TIMER_TIMEOUT = 0x1000
if TYPE_CHECKING:
    from collections.abc import Callable

_VERIFIED_PRODUCT = "custom 8516b768-CLEAN"


def _usb_device(product: str = _VERIFIED_PRODUCT) -> UsbDeviceInfo:
    return UsbDeviceInfo(
        vendor_id=0x3801,
        product_id=0x0001,
        bus_number=0,
        device_address=1,
        product=product,
        serial_number="1a2b3c4d",
        usb_speed=UsbLinkSpeed.SUPER_PLUS_10G_20G,
    )


def test_amd_five_hop_slot_link_is_the_dock_wire_not_the_on_die_switch() -> None:
    fabric = amd_five_hop_fabric()

    telemetry = read_pci_fabric_telemetry(fabric, AMD_ENDPOINT, bridge_bdfs=AMD_BRIDGES)

    assert isinstance(telemetry, PciFabricTelemetry)
    assert [str(hop.bdf) for hop in telemetry.hops] == [
        "0000:00:00.0",
        "0000:01:00.0",
        "0000:02:00.0",
        "0000:03:00.0",
        "0000:04:00.0",
    ]
    assert [hop.is_bridge for hop in telemetry.hops] == [True, True, True, True, False]
    assert telemetry.slot_state is SlotState.ENDPOINT_PRESENT
    # Status comes from the dock's slot port; capability is the weaker of the link's two ends.
    assert telemetry.slot_link == PciLinkHealth(
        current_speed=3,
        max_speed=3,
        current_width=2,
        max_width=4,
    )
    assert telemetry.slot_link is not None
    assert telemetry.slot_link.width_degraded is True
    assert telemetry.slot_link.speed_degraded is False
    assert telemetry.endpoint_link == PciLinkHealth(
        current_speed=5,
        max_speed=5,
        current_width=16,
        max_width=16,
    )
    slot_hop = telemetry.hops[1]
    assert slot_hop.presence_detect is True
    assert slot_hop.dll_link_active is True
    assert slot_hop.eq_complete is True
    assert telemetry.hops[0].presence_detect is None
    assert telemetry.hops[0].dll_link_active is None
    assert telemetry.rebar_sizes_mib == ((0, 16384), (2, 256))


def test_direct_three_hop_topology_reports_a_full_width_slot_link() -> None:
    fabric = direct_three_hop_fabric()

    telemetry = read_pci_fabric_telemetry(
        fabric,
        PciBdf(2, 0, 0),
        bridge_bdfs=(PciBdf(0, 0, 0), PciBdf(1, 0, 0)),
    )

    assert telemetry.slot_link == PciLinkHealth(
        current_speed=3,
        max_speed=3,
        current_width=4,
        max_width=4,
    )
    assert telemetry.slot_link is not None
    assert telemetry.slot_link.width_degraded is False
    assert telemetry.endpoint_link == PciLinkHealth(3, 4, 4, 16)
    assert telemetry.slot_state is SlotState.ENDPOINT_PRESENT
    assert telemetry.rebar_sizes_mib == ()


def test_card_that_is_the_weaker_end_of_the_slot_link_is_not_called_downgraded() -> None:
    fabric = direct_three_hop_fabric()
    # A Gen2 x1 card in the Gen3 x4 slot, trained at everything the card can do.
    card = fabric.functions[2]
    put(card, PCIE_CAP + 0x0C, 2 | (1 << 4), 4)
    put(card, PCIE_CAP + 0x12, 2 | (1 << 4), 2)
    put(fabric.functions[1], PCIE_CAP + 0x12, 2 | (1 << 4) | (1 << 13), 2)

    telemetry = read_pci_fabric_telemetry(
        fabric,
        PciBdf(2, 0, 0),
        bridge_bdfs=(PciBdf(0, 0, 0), PciBdf(1, 0, 0)),
    )

    assert telemetry.slot_link == PciLinkHealth(
        current_speed=2,
        max_speed=2,
        current_width=1,
        max_width=1,
    )
    assert telemetry.slot_link is not None
    assert telemetry.slot_link.speed_degraded is False
    assert telemetry.slot_link.width_degraded is False
    # The dock port on its own would look downgraded; the link as a whole is not.
    assert telemetry.hops[1].link == PciLinkHealth(2, 3, 1, 4)


def test_scan_without_an_endpoint_follows_programmed_buses_passively() -> None:
    fabric = amd_five_hop_fabric()

    layout = scan_pci_fabric(fabric)

    assert [str(hop.bdf) for hop in layout.hops] == [
        "0000:00:00.0",
        "0000:01:00.0",
        "0000:02:00.0",
        "0000:03:00.0",
        "0000:04:00.0",
    ]
    assert layout.endpoint_present is True
    assert fabric.writes == []


def test_empty_slot_reports_link_down_from_the_dock_ports_alone() -> None:
    fabric = SimConfigFabric()
    add_hop(
        fabric,
        0,
        vendor_id=ASM_VENDOR,
        device_id=ASM_DEVICE,
        secondary_bus=1,
        cap=(1, 1),
        sta=(1, 1),
        port_type=PORT_UPSTREAM,
    )
    add_hop(
        fabric,
        1,
        vendor_id=ASM_VENDOR,
        device_id=ASM_DEVICE,
        secondary_bus=2,
        cap=(3, 4),
        sta=(1, 0),
        port_type=PORT_DOWNSTREAM,
        slot=True,
        presence=False,
        dll_active=False,
    )

    telemetry = read_pci_fabric_telemetry(fabric)

    assert [str(hop.bdf) for hop in telemetry.hops] == ["0000:00:00.0", "0000:01:00.0"]
    assert telemetry.slot_state is SlotState.LINK_DOWN
    # Negotiated speed and width are undefined while the data link layer is down.
    assert telemetry.slot_link is None
    assert telemetry.endpoint_link is None
    assert telemetry.hops[1].presence_detect is False
    assert telemetry.hops[1].dll_link_active is False


def test_unprogrammed_bus_numbers_report_unknown_rather_than_an_empty_slot() -> None:
    fabric = SimConfigFabric()
    cold = add_hop(
        fabric,
        0,
        vendor_id=ASM_VENDOR,
        device_id=ASM_DEVICE,
        secondary_bus=1,
        cap=(1, 1),
        sta=(1, 1),
        port_type=PORT_UPSTREAM,
    )
    # A dock nobody has enumerated yet: primary, secondary and subordinate are all zero.
    put(cold, 0x18, 0, 4)

    telemetry = read_pci_fabric_telemetry(fabric)

    assert [str(hop.bdf) for hop in telemetry.hops] == ["0000:00:00.0"]
    assert telemetry.slot_state is SlotState.UNKNOWN
    assert telemetry.slot_link is None
    assert fabric.writes == []


def test_trained_slot_without_an_answering_function_reports_no_endpoint() -> None:
    fabric = SimConfigFabric()
    add_hop(
        fabric,
        0,
        vendor_id=ASM_VENDOR,
        device_id=ASM_DEVICE,
        secondary_bus=1,
        cap=(1, 1),
        sta=(1, 1),
        port_type=PORT_UPSTREAM,
    )
    add_hop(
        fabric,
        1,
        vendor_id=ASM_VENDOR,
        device_id=ASM_DEVICE,
        secondary_bus=2,
        cap=(3, 4),
        sta=(3, 4),
        port_type=PORT_DOWNSTREAM,
        slot=True,
        presence=True,
        dll_active=True,
    )

    telemetry = read_pci_fabric_telemetry(fabric)

    assert telemetry.slot_state is SlotState.NO_ENDPOINT
    assert telemetry.endpoint_link is None
    assert telemetry.slot_link == PciLinkHealth(3, 3, 4, 4)


def test_unreachable_bus_zero_reports_link_down_with_no_hops() -> None:
    telemetry = read_pci_fabric_telemetry(SimConfigFabric())

    assert telemetry.hops == ()
    assert telemetry.slot_state is SlotState.LINK_DOWN
    assert telemetry.slot_link is None
    assert telemetry.endpoint_link is None
    assert telemetry.has_aer_errors is False


def test_hardware_masked_advisory_non_fatal_is_not_an_active_error() -> None:
    fabric = amd_five_hop_fabric()

    status = read_pci_aer_status(fabric, PciBdf(1, 0, 0))
    telemetry = read_pci_fabric_telemetry(fabric, AMD_ENDPOINT, bridge_bdfs=AMD_BRIDGES)

    assert status is not None
    assert status.cap_offset == AER_CAP
    assert status.correctable_raw == ADVISORY_NON_FATAL
    assert status.correctable_mask == 0xE000
    assert status.correctable_active == 0
    assert status.uncorrectable_active == 0
    assert status.has_active_errors is False
    assert telemetry.has_aer_errors is False


def test_unmasked_bad_tlp_and_replay_timeout_are_active_errors() -> None:
    fabric = amd_five_hop_fabric()
    put(
        fabric.functions[1],
        AER_CAP + 0x10,
        ADVISORY_NON_FATAL | _BAD_TLP | _REPLAY_TIMER_TIMEOUT,
        4,
    )

    status = read_pci_aer_status(fabric, PciBdf(1, 0, 0))
    telemetry = read_pci_fabric_telemetry(fabric, AMD_ENDPOINT, bridge_bdfs=AMD_BRIDGES)

    assert status is not None
    assert status.correctable_raw == 0x3040
    assert status.correctable_active == _BAD_TLP | _REPLAY_TIMER_TIMEOUT
    assert status.has_active_errors is True
    assert telemetry.has_aer_errors is True
    assert [hop.aer is not None and hop.aer.has_active_errors for hop in telemetry.hops] == [
        False,
        True,
        False,
        False,
        False,
    ]


def test_active_flags_are_named_and_masked_or_unknown_bits_are_handled() -> None:
    status = PciAerStatus(
        cap_offset=AER_CAP,
        uncorrectable_raw=(1 << 14) | (1 << 20) | (1 << 31),
        uncorrectable_mask=1 << 20,
        uncorrectable_severity=0,
        correctable_raw=_BAD_TLP | _REPLAY_TIMER_TIMEOUT | ADVISORY_NON_FATAL | 1,
        correctable_mask=ADVISORY_NON_FATAL,
    )

    assert status.correctable_error_names == ("Receiver Error", "Bad TLP", "Replay Timer Timeout")
    assert status.uncorrectable_error_names == ("Completion Timeout", "bit 31")
    assert status.to_dict()["correctable_errors"] == [
        "Receiver Error",
        "Bad TLP",
        "Replay Timer Timeout",
    ]
    assert status.header_log == (0, 0, 0, 0)


def test_uncorrectable_error_respects_its_mask_and_carries_the_header_log() -> None:
    fabric = amd_five_hop_fabric()
    put(fabric.functions[4], AER_CAP + 0x04, 0x0040_4000, 4)
    put(fabric.functions[4], AER_CAP + 0x08, 0x0040_0000, 4)

    status = read_pci_aer_status(fabric, AMD_ENDPOINT)

    assert status is not None
    assert status.uncorrectable_raw == 0x0040_4000
    assert status.uncorrectable_active == 0x4000
    assert status.uncorrectable_severity == 0x0046_2030
    assert status.header_log == (0xA000_0000, 0xA000_0001, 0xA000_0002, 0xA000_0003)
    assert status.has_active_errors is True


def test_clear_acknowledges_exactly_the_active_flags_that_were_reported() -> None:
    fabric = amd_five_hop_fabric()
    put(fabric.functions[1], AER_CAP + 0x10, 0x3040, 4)
    put(fabric.functions[1], AER_CAP + 0x04, 0x4000, 4)
    reported = read_pci_fabric_telemetry(fabric, AMD_ENDPOINT, bridge_bdfs=AMD_BRIDGES)
    # This flag latches after the read. Nobody has seen it, so the clear must leave it.
    put(fabric.functions[3], AER_CAP + 0x04, 0x4000, 4)

    clear_pci_aer_errors(fabric, reported)

    # Two writes and no others. A masked flag was never reported as an error, and an
    # unreported flag has not been seen, so neither is touched.
    assert fabric.writes == [
        (1, AER_CAP + 0x04, 0x4000, 4),
        (1, AER_CAP + 0x10, 0x1040, 4),
    ]
    after = read_pci_fabric_telemetry(fabric, AMD_ENDPOINT, bridge_bdfs=AMD_BRIDGES)
    acknowledged, unseen = after.hops[1].aer, after.hops[3].aer
    assert acknowledged is not None
    assert acknowledged.has_active_errors is False
    assert acknowledged.correctable_raw == ADVISORY_NON_FATAL
    assert unseen is not None
    assert unseen.uncorrectable_active == 0x4000


def test_clear_writes_nothing_on_a_clean_path_or_a_function_without_aer() -> None:
    clean = amd_five_hop_fabric()
    clear_pci_aer_errors(
        clean, read_pci_fabric_telemetry(clean, AMD_ENDPOINT, bridge_bdfs=AMD_BRIDGES)
    )
    assert clean.writes == []

    no_aer = SimConfigFabric()
    add_hop(
        no_aer,
        0,
        vendor_id=ASM_VENDOR,
        device_id=ASM_DEVICE,
        secondary_bus=None,
        cap=(1, 1),
        sta=(1, 1),
        port_type=PORT_ENDPOINT,
        aer=False,
    )
    reported = read_pci_fabric_telemetry(no_aer, PciBdf(0, 0, 0))
    assert reported.hops[0].aer is None
    clear_pci_aer_errors(no_aer, reported)
    assert no_aer.writes == []


@pytest.mark.parametrize("empty_header", [0x0000_0000, 0xFFFF_FFFF])
def test_transport_without_extended_capabilities_reports_no_aer(empty_header: int) -> None:
    fabric = SimConfigFabric()
    config = add_hop(
        fabric,
        0,
        vendor_id=ASM_VENDOR,
        device_id=ASM_DEVICE,
        secondary_bus=None,
        cap=(3, 4),
        sta=(3, 4),
        port_type=PORT_ENDPOINT,
        aer=False,
    )
    put(config, 0x100, empty_header, 4)

    assert read_pci_aer_status(fabric, PciBdf(0, 0, 0)) is None
    telemetry = read_pci_fabric_telemetry(fabric, PciBdf(0, 0, 0))
    assert telemetry.hops[0].aer is None
    assert telemetry.has_aer_errors is False
    assert telemetry.slot_link == PciLinkHealth(3, 3, 4, 4)


def test_layout_reuse_skips_the_capability_walk_on_repeat_reads() -> None:
    fabric = amd_five_hop_fabric()
    layout = scan_pci_fabric(fabric, AMD_ENDPOINT, bridge_bdfs=AMD_BRIDGES)
    scan_reads = len(fabric.reads)
    fabric.reads.clear()

    first = read_pci_fabric_telemetry(fabric, layout=layout)
    repeat_reads = len(fabric.reads)
    fabric.reads.clear()
    second = read_pci_fabric_telemetry(fabric, layout=layout)

    assert first == second
    assert len(fabric.reads) == repeat_reads
    assert repeat_reads < scan_reads
    # Per hop: link status, link status 2, two AER status words; plus slot status on the slot port.
    assert repeat_reads == 4 * len(layout.hops) + 1
    assert all(offset not in (0x00, 0x34, AER_CAP) for _bus, offset, _size in fabric.reads)


def test_bridge_snapshot_decodes_only_the_verified_firmware_build() -> None:
    fabric = amd_five_hop_fabric()
    build = next(iter(VERIFIED_ASM24_FIRMWARE_BUILDS))

    bridge = read_asm24_bridge_telemetry(fabric, firmware_version=build)

    assert bridge == Asm24BridgeTelemetry(
        firmware_version=build,
        ltssm_state=0x78,
        link_up=True,
        bridge_vendor_id=ASM_VENDOR,
        bridge_device_id=ASM_DEVICE,
        dma_fence_counter=0x19,
    )
    assert read_asm24_bridge_telemetry(fabric, firmware_version="deadbeef-DIRTY") is None
    assert read_asm24_bridge_telemetry(direct_three_hop_fabric(), firmware_version=build) is None


def test_bridge_registers_are_not_decoded_when_they_disagree_with_the_bridge_pci_ids() -> None:
    fabric = amd_five_hop_fabric()
    # The identity register no longer names the chip that answers at 00:00.0, which is
    # what moved registers in a different firmware would look like.
    fabric.xdata[0xB410] = bytes((0x1B, 0x21, 0x24, 0x63)) + bytes(12)

    dock = read_chestnut_dock_telemetry(fabric, usb_device=_usb_device())

    assert dock.bridge is None
    assert dock.bridge_unavailable_reason is not None
    assert "1b21:2463" in dock.bridge_unavailable_reason
    assert "1b21:2464" in dock.bridge_unavailable_reason
    # The PCI half of the report does not depend on those registers.
    assert dock.fabric.slot_state is SlotState.ENDPOINT_PRESENT


def test_dock_telemetry_states_why_the_bridge_snapshot_is_missing() -> None:
    fabric = amd_five_hop_fabric()
    endpoint = PciEndpoint(
        session=fabric,
        bdf=AMD_ENDPOINT,
        identity=PciIdentity(vendor_id=AMD_VENDOR, device_id=0x7590, class_code=0x030000),
        bars=(PciBarInfo(index=0, base=0, size=1 << 20, prefetch=True, is_64bit=True),),
        bridge_bdfs=AMD_BRIDGES,
    )

    verified = read_chestnut_dock_telemetry(fabric, endpoint=endpoint, usb_device=_usb_device())
    unknown = read_chestnut_dock_telemetry(
        fabric,
        endpoint=endpoint,
        usb_device=_usb_device("custom 0badc0de-DIRTY"),
    )
    anonymous = read_chestnut_dock_telemetry(fabric, endpoint=endpoint)
    plain = read_chestnut_dock_telemetry(direct_three_hop_fabric(), usb_device=_usb_device())

    assert isinstance(verified, ChestnutDockTelemetry)
    assert verified.bridge is not None
    assert verified.bridge.link_up is True
    assert verified.bridge_unavailable_reason is None
    assert verified.usb == _usb_device()
    assert verified.fabric.slot_state is SlotState.ENDPOINT_PRESENT
    assert unknown.bridge is None
    assert unknown.bridge_unavailable_reason is not None
    assert "0badc0de-DIRTY" in unknown.bridge_unavailable_reason
    assert anonymous.bridge is None
    assert anonymous.bridge_unavailable_reason is not None
    assert plain.bridge is None
    assert plain.bridge_unavailable_reason is not None
    assert plain.fabric.slot_state is SlotState.ENDPOINT_PRESENT


def test_endpoint_helpers_delegate_to_the_fabric_readers() -> None:
    fabric = amd_five_hop_fabric()
    put(fabric.functions[2], AER_CAP + 0x10, _BAD_TLP, 4)
    endpoint = PciEndpoint(
        session=fabric,
        bdf=AMD_ENDPOINT,
        identity=PciIdentity(vendor_id=AMD_VENDOR, device_id=0x7590, class_code=0x030000),
        bars=(),
        bridge_bdfs=AMD_BRIDGES,
    )

    before = endpoint.read_telemetry(usb_device=_usb_device())
    cleared = endpoint.clear_aer_errors()
    after = endpoint.read_telemetry(usb_device=_usb_device())

    assert before.fabric.has_aer_errors is True
    # The clear hands back the reading it acted on, so what it erased is never lost.
    assert cleared.fabric == before.fabric
    assert after.fabric.has_aer_errors is False
    assert after.fabric.hops[2].aer is not None
    assert after.fabric.hops[2].aer.correctable_raw == 0


def _weaker_card_fabric() -> SimConfigFabric:
    fabric = direct_three_hop_fabric()
    card = fabric.functions[2]
    put(card, PCIE_CAP + 0x0C, 2 | (1 << 4), 4)
    put(card, PCIE_CAP + 0x12, 2 | (1 << 4), 2)
    put(fabric.functions[1], PCIE_CAP + 0x12, 2 | (1 << 4) | (1 << 13), 2)
    return fabric


def _slot_down_fabric() -> SimConfigFabric:
    fabric = direct_three_hop_fabric()
    slot_port = fabric.functions[1]
    status = int.from_bytes(slot_port[PCIE_CAP + 0x12 : PCIE_CAP + 0x14], "little")
    put(slot_port, PCIE_CAP + 0x12, status & ~(1 << 13), 2)
    return fabric


def _no_slot_flag_fabric() -> SimConfigFabric:
    fabric = direct_three_hop_fabric()
    for config in fabric.functions.values():
        flags = int.from_bytes(config[PCIE_CAP + 0x02 : PCIE_CAP + 0x04], "little")
        put(config, PCIE_CAP + 0x02, flags & ~(1 << 8), 2)
    return fabric


def _lone_endpoint_fabric() -> SimConfigFabric:
    fabric = SimConfigFabric()
    add_hop(
        fabric,
        0,
        vendor_id=AMD_VENDOR,
        device_id=0x7590,
        secondary_bus=None,
        cap=(4, 8),
        sta=(3, 4),
        port_type=PORT_ENDPOINT,
    )
    return fabric


_DIRECT_BRIDGES = (PciBdf(0, 0, 0), PciBdf(1, 0, 0))
_DIRECT_ENDPOINT = PciBdf(2, 0, 0)


@pytest.mark.parametrize(
    ("build", "endpoint_bdf", "bridge_bdfs"),
    [
        (amd_five_hop_fabric, AMD_ENDPOINT, AMD_BRIDGES),
        (direct_three_hop_fabric, _DIRECT_ENDPOINT, _DIRECT_BRIDGES),
        (_weaker_card_fabric, _DIRECT_ENDPOINT, _DIRECT_BRIDGES),
        (_slot_down_fabric, _DIRECT_ENDPOINT, _DIRECT_BRIDGES),
        (_no_slot_flag_fabric, _DIRECT_ENDPOINT, _DIRECT_BRIDGES),
        (_lone_endpoint_fabric, PciBdf(0, 0, 0), ()),
    ],
    ids=["amd-five-hop", "direct", "weaker-card", "slot-down", "no-slot-flag", "lone-endpoint"],
)
def test_cheap_slot_link_read_agrees_with_the_full_fabric_telemetry(
    build: "Callable[[], SimConfigFabric]",
    endpoint_bdf: PciBdf,
    bridge_bdfs: tuple[PciBdf, ...],
) -> None:
    full = read_pci_fabric_telemetry(build(), endpoint_bdf, bridge_bdfs=bridge_bdfs)
    fabric = build()

    cheap = read_pci_slot_link_health(fabric, endpoint_bdf, bridge_bdfs=bridge_bdfs)

    assert cheap == full.slot_link
    assert fabric.writes == []


def test_path_with_no_slot_flag_treats_the_second_hop_as_the_slot() -> None:
    fabric = _no_slot_flag_fabric()

    full = read_pci_fabric_telemetry(fabric, _DIRECT_ENDPOINT, bridge_bdfs=_DIRECT_BRIDGES)
    cheap = read_pci_slot_link_health(fabric, _DIRECT_ENDPOINT, bridge_bdfs=_DIRECT_BRIDGES)

    # Hop 0 is the bridge's own Gen1 x1 upstream port; the card hangs off hop 1.
    assert full.hops[0].link == PciLinkHealth(1, 1, 1, 1)
    assert full.slot_link == PciLinkHealth(3, 3, 4, 4)
    assert cheap == PciLinkHealth(3, 3, 4, 4)


def test_cheap_slot_link_read_reports_the_dock_wire_and_stops_at_the_slot() -> None:
    fabric = amd_five_hop_fabric()
    scan = amd_five_hop_fabric()
    scan_pci_fabric(scan, AMD_ENDPOINT, bridge_bdfs=AMD_BRIDGES)

    link = read_pci_slot_link_health(fabric, AMD_ENDPOINT, bridge_bdfs=AMD_BRIDGES)

    assert link == PciLinkHealth(current_speed=3, max_speed=3, current_width=2, max_width=4)
    # Only the dock's two ports and the card's upstream port are consulted.
    assert {bus for bus, _offset, _size in fabric.reads} == {0, 1, 2}
    assert len(fabric.reads) < len(scan.reads) / 3


def test_cheap_slot_link_read_declines_when_a_port_has_no_pcie_capability() -> None:
    fabric = direct_three_hop_fabric()
    for config in fabric.functions.values():
        config[0x34] = 0

    assert read_pci_slot_link_health(fabric, _DIRECT_ENDPOINT, bridge_bdfs=_DIRECT_BRIDGES) is None


def test_endpoint_reads_its_slot_link_through_the_recorded_bridge_path() -> None:
    fabric = amd_five_hop_fabric()
    endpoint = PciEndpoint(
        session=fabric,
        bdf=AMD_ENDPOINT,
        identity=PciIdentity(vendor_id=AMD_VENDOR, device_id=0x7590, class_code=0x030000),
        bars=(),
        bridge_bdfs=AMD_BRIDGES,
    )

    assert endpoint.read_slot_link_health() == PciLinkHealth(3, 3, 2, 4)
    assert endpoint.read_link_health() == PciLinkHealth(5, 5, 16, 16)


def test_telemetry_values_are_frozen_and_json_serialisable() -> None:
    fabric = amd_five_hop_fabric()
    telemetry = read_chestnut_dock_telemetry(
        fabric,
        endpoint=PciEndpoint(
            session=fabric,
            bdf=AMD_ENDPOINT,
            identity=PciIdentity(vendor_id=AMD_VENDOR, device_id=0x7590, class_code=0x030000),
            bars=(),
            bridge_bdfs=AMD_BRIDGES,
        ),
        usb_device=_usb_device(),
    )

    payload = json.loads(json.dumps(telemetry.to_dict()))

    assert payload["usb"]["speed"] == "SuperSpeedPlus 10/20 Gbps"
    assert payload["usb"]["firmware_version"] == "8516b768-CLEAN"
    assert payload["bridge"]["ltssm_state"] == 0x78
    assert payload["fabric"]["slot_state"] == "endpoint_present"
    assert payload["fabric"]["slot_link"] == {
        "current_speed": 3,
        "max_speed": 3,
        "current_width": 2,
        "max_width": 4,
        "speed_degraded": False,
        "width_degraded": True,
    }
    assert len(payload["fabric"]["hops"]) == 5
    assert payload["fabric"]["hops"][1]["aer"]["correctable_active"] == 0
    assert not hasattr(telemetry, "__dict__")
    with pytest.raises(FrozenInstanceError):
        setattr(telemetry, "bridge", None)  # noqa: B010
    assert isinstance(telemetry.fabric.hops[1].aer, PciAerStatus)


def test_telemetry_enums_flags_and_rebar_size_preserve_unknown_bits() -> None:
    assert PciePortType.from_pcie(0x0) is PciePortType.ENDPOINT
    assert PciePortType.from_pcie(0x6) is PciePortType.DOWNSTREAM_PORT
    assert PciePortType.from_pcie(0xF) is None

    reserved_bit = 1 << 30
    aer = PciAerStatus(
        cap_offset=0x100,
        uncorrectable_raw=int(PciAerUncorrectable.COMPLETION_TIMEOUT | reserved_bit),
        uncorrectable_mask=0,
        uncorrectable_severity=int(PciAerUncorrectable.COMPLETION_TIMEOUT),
        correctable_raw=int(PciAerCorrectable.BAD_TLP | reserved_bit),
        correctable_mask=0,
    )
    assert isinstance(aer.uncorrectable_active, PciAerUncorrectable)
    assert isinstance(aer.correctable_active, PciAerCorrectable)
    assert PciAerUncorrectable.COMPLETION_TIMEOUT in aer.uncorrectable_active
    assert aer.uncorrectable_active & reserved_bit == reserved_bit
    assert aer.uncorrectable_error_names == ("Completion Timeout", "bit 30")
    assert aer.correctable_error_names == ("Bad TLP", "bit 30")
    assert type(aer.to_dict()["uncorrectable_active"]) is int

    bar_size = RebarBarSize(bar_index=0, size_mib=16384)
    assert bar_size == (0, 16384)
    assert (bar_size.bar_index, bar_size.size_mib) == (0, 16384)

    assert set(_AER_CORRECTABLE_NAMES) == set(PciAerCorrectable)
    assert set(_AER_UNCORRECTABLE_NAMES) == set(PciAerUncorrectable)
