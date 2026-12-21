import itertools
from typing import TYPE_CHECKING

import pytest

from chestnut_pci import (
    BarMemory,
    MmioRegion,
    PciBdf,
    PcieCompletionError,
    PciEndpoint,
    open_pci_endpoint,
)
from chestnut_runtime import discover_usb_devices, open_usb_session, setup_pci_bars

if TYPE_CHECKING:
    from chestnut_pci import PciTransport

_BAR_ALIGNMENT = 2 << 20
_REQUIRED_BARS = frozenset({0, 2, 5})
_RX9060_BDF = PciBdf(4, 0, 0)
_AMD_VENDOR_ID = 0x1002
_PCI_DISPLAY_BASE_CLASS = 0x03
_PCI_VENDOR_ID_OFFSET = 0x00
_PCI_COMMAND_OFFSET = 0x04
_PCI_COMMAND_DECODE_MASK = 0x07
_MIN_REBAR_BAR0_SIZE = 4 << 30
_MIN_REBAR_BAR2_SIZE = 256 << 20
_MIN_BAR5_SIZE = 512 << 10
_PCI_CAP_ID_PCIE = 0x10
_PCI_EXT_CAP_ID_REBAR = 0x0015
_REBAR_64BIT_PREFETCH_MASK = (1 << 21) - 1
_REBAR_32BIT_MASK = (1 << 12) - 1


def _assert_pcie_aspm_disabled(session: "PciTransport", bdf: PciBdf) -> None:
    ptr = session.pci_config_read(bdf.bus, bdf.device, bdf.function, 0x34, 1) & 0xFC
    visited: set[int] = set()
    while 0x40 <= ptr <= 0xFC and ptr not in visited:
        visited.add(ptr)
        cap_id = session.pci_config_read(bdf.bus, bdf.device, bdf.function, ptr, 1)
        if cap_id == _PCI_CAP_ID_PCIE:
            link_ctrl = session.pci_config_read(bdf.bus, bdf.device, bdf.function, ptr + 0x10, 2)
            assert (link_ctrl & 0x3) == 0, f"ASPM enabled on {bdf}: link_ctrl=0x{link_ctrl:04X}"
            return
        ptr = session.pci_config_read(bdf.bus, bdf.device, bdf.function, ptr + 1, 1) & 0xFC
    pytest.fail(f"PCIe capability 0x10 not found on {bdf}")


def _walk_routed_path_bridges(session: "PciTransport", target_bus: int) -> list[PciBdf]:
    bridges: list[PciBdf] = []
    bus = 0
    while bus < target_bus:
        matched: tuple[PciBdf, int] | None = None
        for device in range(32):
            try:
                id_reg = session.pci_config_read(bus, device, 0, 0x00, 4)
            except PcieCompletionError:
                continue
            if (id_reg & 0xFFFF) in (0x0000, 0xFFFF):
                continue
            hdr = (session.pci_config_read(bus, device, 0, 0x0C, 4) >> 16) & 0x7F
            if hdr != 0x01:
                continue
            bus_nums = session.pci_config_read(bus, device, 0, 0x18, 4)
            sec = (bus_nums >> 8) & 0xFF
            sub = (bus_nums >> 16) & 0xFF
            if bus < sec <= target_bus <= sub:
                matched = (PciBdf(bus, device, 0), sec)
                break
        assert matched is not None, f"No Type 1 bridge on bus {bus} routes target bus {target_bus}"
        bridges.append(matched[0])
        bus = matched[1]
    return bridges


def _assert_rebar_entries_maximized(endpoint: PciEndpoint) -> set[int]:
    resized_bars: set[int] = set()
    ptr = 0x100
    visited: set[int] = set()
    while 0x100 <= ptr <= 0xFFC and ptr not in visited:
        visited.add(ptr)
        hdr = endpoint.config_read(ptr, 4)
        if hdr in (0, 0xFFFF_FFFF):
            break
        if (hdr & 0xFFFF) == _PCI_EXT_CAP_ID_REBAR:
            ctrl0 = endpoint.config_read(ptr + 0x08, 4)
            num_bars = (ctrl0 >> 5) & 0x7
            assert num_bars >= 2
            for k in range(num_bars):
                cap = endpoint.config_read(ptr + 0x04 + 8 * k, 4)
                ctrl = ctrl0 if k == 0 else endpoint.config_read(ptr + 0x08 + 8 * k, 4)
                bar_idx = ctrl & 0x7
                bar_info = endpoint.bar(bar_idx)
                usable_mask = (
                    _REBAR_64BIT_PREFETCH_MASK
                    if (bar_info.is_64bit and bar_info.prefetch)
                    else _REBAR_32BIT_MASK
                )
                usable = ((cap >> 4) & 0x0FFF_FFFF) & usable_mask
                assert usable != 0
                expected_idx = usable.bit_length() - 1
                actual_idx = (ctrl >> 8) & 0x3F
                assert actual_idx == expected_idx
                assert bar_info.size == (1 << (expected_idx + 20))
                resized_bars.add(bar_idx)
        ptr = (hdr >> 20) & 0xFFC
    return resized_bars


def test_bar_setup_assigns_aligned_nonoverlapping_required_bars() -> None:
    devices = discover_usb_devices()
    assert devices, "No accessible Chestnut USB adapter discovered"

    with open_usb_session(devices[0]) as session:
        bars = setup_pci_bars(session)

    bars_by_index = {bar.index: bar for bar in bars}
    assert bars_by_index.keys() >= _REQUIRED_BARS
    for index in _REQUIRED_BARS:
        bar = bars_by_index[index]
        assert bar.base != 0
        assert bar.size != 0
        assert bar.base % _BAR_ALIGNMENT == 0

    ordered_bars = sorted(bars, key=lambda bar: bar.base)
    for lower, higher in itertools.pairwise(ordered_bars):
        assert lower.base + lower.size <= higher.base


def test_open_pci_endpoint_discovers_rx9060_and_exposes_mmio_and_bar_memory() -> None:
    devices = discover_usb_devices()
    assert devices, "No accessible Chestnut USB adapter discovered"

    with open_usb_session(devices[0]) as session:
        endpoint = open_pci_endpoint(session)
        assert endpoint.bdf == _RX9060_BDF
        assert endpoint.identity.vendor_id == _AMD_VENDOR_ID
        assert endpoint.identity.base_class == _PCI_DISPLAY_BASE_CLASS
        assert endpoint.bar(0).size >= _MIN_REBAR_BAR0_SIZE
        assert endpoint.bar(2).size >= _MIN_REBAR_BAR2_SIZE
        assert endpoint.bar(5).size >= _MIN_BAR5_SIZE
        assert {0, 2} <= _assert_rebar_entries_maximized(endpoint)
        path_bridges = _walk_routed_path_bridges(session, endpoint.bdf.bus)
        assert len(path_bridges) == 4
        for bridge_bdf in path_bridges:
            _assert_pcie_aspm_disabled(session, bridge_bdf)
        _assert_pcie_aspm_disabled(session, endpoint.bdf)
        assert endpoint.config_read(_PCI_VENDOR_ID_OFFSET, 2) == _AMD_VENDOR_ID
        assert (
            endpoint.config_read(_PCI_COMMAND_OFFSET, 1) & _PCI_COMMAND_DECODE_MASK
        ) == _PCI_COMMAND_DECODE_MASK
        assert isinstance(endpoint.bar_mmio(5), MmioRegion)
        assert isinstance(endpoint.bar_memory(0), BarMemory)
