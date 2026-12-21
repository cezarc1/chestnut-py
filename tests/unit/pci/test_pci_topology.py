import struct
from dataclasses import FrozenInstanceError, dataclass, field

import pytest
from typing_extensions import override

from chestnut_pci import (
    MAX_PCI_BRIDGE_DEPTH,
    PCI_DISPLAY_BASE_CLASS,
    PCI_MEMORY_BASE,
    PCI_PREFETCH_MEMORY_BASE,
    BarMemory,
    MmioRegion,
    PciBarInfo,
    PciBarNotFoundError,
    PciBdf,
    PciCapabilityError,
    PciConfigError,
    PcieCompletionError,
    PciEndpoint,
    PciIdentity,
    PciTopologyError,
    open_pci_endpoint,
    read_pci_identity,
    setup_pci_bars,
)
from chestnut_pci.pci import PcieLinkSpeed, PciLinkHealth, read_pci_link_health
from tests.unit.runtime import StubPciTransport

_UR = 0b001
_CA = 0b100
_BAR0_OFF = 0x10
_BAR5_OFF = 0x24


def _read_cfg_word(buf: bytearray, offset: int, size: int) -> int:
    return int.from_bytes(buf[offset : offset + size], "little")


def _write_cfg_word(buf: bytearray, offset: int, value: int, size: int) -> None:
    buf[offset : offset + size] = value.to_bytes(size, "little")


@dataclass
class _SimFunction:
    config: bytearray = field(default_factory=lambda: bytearray(4096))

    def snapshot(self) -> bytes:
        return bytes(self.config)

    def read(self, offset: int, size: int) -> int:
        return _read_cfg_word(self.config, offset, size)

    def write(self, offset: int, value: int, size: int) -> None:
        _write_cfg_word(self.config, offset, value, size)


@dataclass
class _SimBridge(_SimFunction):
    downstream_segment: str = ""

    @property
    def secondary_bus(self) -> int:
        return self.config[0x19]

    @property
    def subordinate_bus(self) -> int:
        return self.config[0x1A]


@dataclass
class _SimEndpoint(_SimFunction):
    bar_sizes: dict[int, int] = field(default_factory=dict)
    bar_flags: dict[int, int] = field(default_factory=dict)
    rebar_offsets: dict[int, int] = field(default_factory=dict)
    _sizing_low: set[int] = field(default_factory=set)
    _sizing_high: set[int] = field(default_factory=set)

    @override
    def read(self, offset: int, size: int) -> int:
        if size == 4 and _BAR0_OFF <= offset <= _BAR5_OFF and (offset & 0x3) == 0:
            slot = (offset - _BAR0_OFF) // 4
            if slot in self._sizing_low:
                bar_size = self.bar_sizes.get(slot, 0)
                if bar_size == 0:
                    return 0
                flags = self.bar_flags.get(slot, 0)
                return ((~(bar_size - 1)) & 0xFFFF_FFF0) | (flags & 0xF)
            if (slot - 1) in self._sizing_high:
                bar_size = self.bar_sizes.get(slot - 1, 0)
                return ((~(bar_size - 1)) >> 32) & 0xFFFF_FFFF
        return super().read(offset, size)

    @override
    def write(self, offset: int, value: int, size: int) -> None:
        if size == 4 and _BAR0_OFF <= offset <= _BAR5_OFF and (offset & 0x3) == 0:
            slot = (offset - _BAR0_OFF) // 4
            if slot in self.bar_flags:
                flags = self.bar_flags[slot]
                if value == 0xFFFF_FFFF:
                    self._sizing_low.add(slot)
                    return
                self._sizing_low.discard(slot)
                if flags & 0x1:
                    super().write(offset, (value & 0xFFFF_FFFC) | (flags & 0x3), 4)
                else:
                    super().write(offset, (value & 0xFFFF_FFF0) | (flags & 0xF), 4)
                return
            if (slot - 1) in self.bar_flags and ((self.bar_flags[slot - 1] >> 1) & 0x3) == 2:
                if value == 0xFFFF_FFFF:
                    self._sizing_high.add(slot - 1)
                    return
                self._sizing_high.discard(slot - 1)
                super().write(offset, value, 4)
                return
            # Unimplemented BAR slots are hardwired read-only zero in PCIe config space.
            return

        super().write(offset, value, size)
        if size == 4 and offset in self.rebar_offsets:
            bar_index = self.rebar_offsets[offset]
            size_index = (value >> 8) & 0x3F
            if bar_index in self.bar_sizes:
                self.bar_sizes[bar_index] = 1 << (20 + size_index)


@dataclass(frozen=True, slots=True)
class _HeaderSpec:
    vendor_id: int
    device_id: int
    class_code: int
    revision_id: int = 0
    header_type: int = 0x00
    aspm_cap_offset: int | None = 0x60
    aspm_link_ctrl: int = 0x0043


def _init_header(fn: _SimFunction, spec: _HeaderSpec) -> None:
    _write_cfg_word(fn.config, 0x00, (spec.device_id << 16) | spec.vendor_id, 4)
    _write_cfg_word(fn.config, 0x08, (spec.class_code << 8) | (spec.revision_id & 0xFF), 4)
    fn.config[0x0E] = spec.header_type
    if spec.aspm_cap_offset is not None:
        fn.config[0x34] = spec.aspm_cap_offset
        fn.config[spec.aspm_cap_offset] = 0x10
        fn.config[spec.aspm_cap_offset + 1] = 0x00
        _write_cfg_word(fn.config, spec.aspm_cap_offset + 0x10, spec.aspm_link_ctrl, 2)


def _make_bridge(
    downstream_segment: str,
    *,
    ids: tuple[int, int] = (0x174C, 0x2463),
    buses: tuple[int, int, int] = (0, 0, 0),
    command: int = 0,
    aspm_link_ctrl: int = 0x0043,
) -> _SimBridge:
    bridge = _SimBridge(downstream_segment=downstream_segment)
    _init_header(
        bridge,
        _HeaderSpec(
            vendor_id=ids[0],
            device_id=ids[1],
            class_code=0x060400,
            header_type=0x01,
            aspm_link_ctrl=aspm_link_ctrl,
        ),
    )
    _write_cfg_word(bridge.config, 0x04, command, 1)
    primary, secondary, subordinate = buses
    _write_cfg_word(
        bridge.config,
        0x18,
        primary | (secondary << 8) | (subordinate << 16),
        4,
    )
    return bridge


def _install_rebar(
    ep: _SimEndpoint,
    pointer: int,
    entries: tuple[tuple[int, int, int], ...],
    *,
    next_ptr: int = 0,
    num_bars_override: int | None = None,
) -> None:
    """Install PCIe §7.8.6 ReBAR capability entries: (bar_index, cap_sizes_mask, current_idx)."""
    _write_cfg_word(ep.config, pointer, 0x0015 | (next_ptr << 20), 4)
    num_bars = len(entries) if num_bars_override is None else num_bars_override
    for k, (bar_index, cap_sizes, cur_idx) in enumerate(entries):
        cap_off = pointer + 0x04 + 8 * k
        ctrl_off = pointer + 0x08 + 8 * k
        if cap_off + 4 <= 4096:
            _write_cfg_word(ep.config, cap_off, (cap_sizes << 4) | 0xF, 4)
        if ctrl_off + 4 <= 4096:
            num_field = (num_bars & 0x7) << 5 if k == 0 else (0x5 << 5)
            ctrl_val = 0xA5A4_0000 | ((cur_idx & 0x3F) << 8) | num_field | (bar_index & 0x7)
            _write_cfg_word(ep.config, ctrl_off, ctrl_val, 4)
            ep.rebar_offsets[ctrl_off] = bar_index


class _SimPciFabric(StubPciTransport):
    def __init__(self, segments: dict[str, dict[tuple[int, int], _SimFunction]]) -> None:
        self.segments = segments
        self.link_checks = 0
        self.memory: dict[int, int] = {}
        self.fail_write: tuple[int, int, int, int, int | None] | None = None
        # Every write that reached a function, as (function, offset, value, size).
        self.writes: list[tuple[_SimFunction, int, int, int]] = []

    def snapshot_all(self) -> dict[tuple[str, int, int], bytes]:
        return {
            (seg_name, dev, fn): func.snapshot()
            for seg_name, funcs in self.segments.items()
            for (dev, fn), func in funcs.items()
        }

    def _route(self, bus: int, device: int, function: int) -> _SimFunction | None:
        if bus == 0:
            return self.segments["root"].get((device, function))
        seg_name = "root"
        for _ in range(32):
            seg = self.segments[seg_name]
            matching: list[_SimBridge] = [
                func
                for func in seg.values()
                if isinstance(func, _SimBridge)
                and func.secondary_bus > 0
                and func.secondary_bus <= bus <= func.subordinate_bus
            ]
            if len(matching) != 1:
                raise PcieCompletionError(_UR)
            bridge = matching[0]
            if bus == bridge.secondary_bus:
                return self.segments[bridge.downstream_segment].get((device, function))
            seg_name = bridge.downstream_segment
        raise PcieCompletionError(_UR)

    @override
    def verify_link(self) -> None:
        self.link_checks += 1

    @override
    def pci_config_read(
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        size: int = 4,
    ) -> int:
        func = self._route(bus, device, function)
        if func is None:
            return (1 << (8 * size)) - 1
        return func.read(offset, size)

    @override
    def pci_config_write(
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        value: int,
        size: int = 4,
    ) -> None:
        func = self._route(bus, device, function)
        if func is None:
            raise PcieCompletionError(_UR)
        if self.fail_write is not None:
            f_bus, f_dev, f_fn, f_off, f_val = self.fail_write
            if (bus, device, function, offset) == (f_bus, f_dev, f_fn, f_off) and (
                f_val is None or value == f_val
            ):
                self.fail_write = None
                raise PcieCompletionError(_CA)
        self.writes.append((func, offset, value, size))
        func.write(offset, value, size)

    @override
    def pcie_mem_read(self, address: int, size: int) -> bytes:
        assert (address & 0x3) == 0
        assert (size & 0x3) == 0
        return b"".join(
            self.memory.get(address + off, 0).to_bytes(4, "little") for off in range(0, size, 4)
        )

    @override
    def pcie_mem_write(self, address: int, data: bytes | bytearray | memoryview) -> None:
        raw = self._to_bytes(data)
        assert (address & 0x3) == 0
        assert (len(raw) & 0x3) == 0
        for off in range(0, len(raw), 4):
            self.memory[address + off] = struct.unpack_from("<I", raw, off)[0]


def _make_nvidia_rtx4090_fabric(*, cold: bool = True) -> tuple[_SimPciFabric, _SimEndpoint]:
    gpu = _SimEndpoint(
        bar_sizes={
            0: 16 << 20,
            1: 256 << 20,
            3: 32 << 20,
            5: 0x80,
        },
        bar_flags={
            0: 0x0,
            1: 0xC,
            3: 0xC,
            5: 0x1,
        },
    )
    _init_header(
        gpu,
        _HeaderSpec(
            vendor_id=0x10DE,
            device_id=0x2684,
            class_code=0x030000,
            revision_id=0xA1,
            header_type=0x80,
        ),
    )
    for slot, flags in gpu.bar_flags.items():
        _write_cfg_word(gpu.config, _BAR0_OFF + 4 * slot, flags, 4)
    # Entry 0: BAR3 (32 MiB = bit 5); Entry 1: BAR1 (256 MiB..32 GiB = bits 8..15).
    _install_rebar(
        gpu,
        0x100,
        (
            (3, 1 << 5, 5),
            (1, 0xFF << 8, 8),
        ),
    )

    audio = _SimEndpoint()
    _init_header(
        audio,
        _HeaderSpec(
            vendor_id=0x10DE,
            device_id=0x22BA,
            class_code=0x040300,
            revision_id=0xA1,
            header_type=0x80,
        ),
    )

    b0 = _make_bridge(
        "link1",
        buses=(0, 0, 0) if cold else (0, 1, 2),
        command=0 if cold else 0x07,
    )
    b1 = _make_bridge(
        "gpu_slot",
        buses=(0, 0, 0) if cold else (1, 2, 2),
        command=0 if cold else 0x07,
    )
    fabric = _SimPciFabric(
        {
            "root": {(0, 0): b0},
            "link1": {(0, 0): b1},
            "gpu_slot": {(0, 0): gpu, (0, 1): audio},
        }
    )
    return fabric, gpu


def _make_amd_navi_switch_fabric(*, cold: bool = True) -> tuple[_SimPciFabric, _SimEndpoint]:
    gpu = _SimEndpoint(
        bar_sizes={
            0: 256 << 20,
            2: 2 << 20,
            4: 0x100,
            5: 512 << 10,
        },
        bar_flags={
            0: 0xC,
            2: 0xC,
            4: 0x1,
            5: 0x0,
        },
    )
    _init_header(
        gpu,
        _HeaderSpec(
            vendor_id=0x1002,
            device_id=0x7590,
            class_code=0x030000,
            revision_id=0xC8,
            header_type=0x80,
        ),
    )
    for slot, flags in gpu.bar_flags.items():
        _write_cfg_word(gpu.config, _BAR0_OFF + 4 * slot, flags, 4)
    # Entry 0: BAR0 (256 MiB..8 GiB = bits 8..13); Entry 1: BAR2 (2 MiB..256 MiB = bits 1..8).
    _install_rebar(
        gpu,
        0x100,
        (
            (0, 0x3F << 8, 8),
            (2, 0xFF << 1, 1),
        ),
    )

    audio = _SimEndpoint()
    _init_header(
        audio,
        _HeaderSpec(
            vendor_id=0x1002,
            device_id=0xAB40,
            class_code=0x040300,
            header_type=0x80,
        ),
    )

    segments: dict[str, dict[tuple[int, int], _SimFunction]] = {
        "root": {
            (0, 0): _make_bridge(
                "b1",
                buses=(0, 0, 0) if cold else (0, 1, 4),
                command=0 if cold else 0x07,
            )
        },
        "b1": {
            (0, 0): _make_bridge(
                "b2",
                ids=(0x1002, 0x1478),
                buses=(0, 0, 0) if cold else (1, 2, 4),
                command=0 if cold else 0x07,
            )
        },
        "b2": {
            (0, 0): _make_bridge(
                "b3",
                ids=(0x1002, 0x1479),
                buses=(0, 0, 0) if cold else (2, 3, 4),
                command=0 if cold else 0x07,
            )
        },
        "b3": {
            (0, 0): _make_bridge(
                "gpu_bus",
                ids=(0x1002, 0x1479),
                buses=(0, 0, 0) if cold else (3, 4, 4),
                command=0 if cold else 0x07,
            )
        },
        "gpu_bus": {(0, 0): gpu, (0, 1): audio},
    }
    return _SimPciFabric(segments), gpu


@pytest.mark.parametrize("cold", [True, False])
def test_nvidia_direct_slot_multifunction_and_multi_entry_rebar_32gib(
    *,
    cold: bool,
) -> None:
    fabric, gpu = _make_nvidia_rtx4090_fabric(cold=cold)

    endpoint = open_pci_endpoint(fabric)

    assert isinstance(endpoint, PciEndpoint)
    assert endpoint.bdf == PciBdf(bus=2, device=0, function=0)
    assert str(endpoint.bdf) == "0000:02:00.0"
    assert endpoint.identity == PciIdentity(
        vendor_id=0x10DE,
        device_id=0x2684,
        revision_id=0xA1,
        class_code=0x030000,
    )
    assert endpoint.identity.base_class == PCI_DISPLAY_BASE_CLASS
    assert endpoint.identity.subclass == 0x00
    assert endpoint.identity.prog_if == 0x00

    assert endpoint.bars == (
        PciBarInfo(index=0, base=PCI_MEMORY_BASE, size=16 << 20, prefetch=False, is_64bit=False),
        PciBarInfo(
            index=1,
            base=PCI_PREFETCH_MEMORY_BASE,
            size=32 << 30,
            prefetch=True,
            is_64bit=True,
        ),
        PciBarInfo(
            index=3,
            base=PCI_PREFETCH_MEMORY_BASE + (32 << 30),
            size=32 << 20,
            prefetch=True,
            is_64bit=True,
        ),
    )
    # 6-bit size_index = 15 (32 GiB) written into REBAR_CTRL(1), preserving [31:14] (0xA5A4).
    ctrl1 = _read_cfg_word(gpu.config, 0x110, 4)
    assert (ctrl1 >> 8) & 0x3F == 15
    assert ctrl1 & 0xFFFF_C000 == 0xA5A4_0000

    # Subordinate buses tightened to 2 on both bridges; ASPM cleared on path bridges and endpoint.
    b0 = fabric.segments["root"][(0, 0)]
    b1 = fabric.segments["link1"][(0, 0)]
    assert isinstance(b0, _SimBridge)
    assert (b0.secondary_bus, b0.subordinate_bus) == (1, 2)
    assert isinstance(b1, _SimBridge)
    assert (b1.secondary_bus, b1.subordinate_bus) == (2, 2)
    assert (_read_cfg_word(b0.config, 0x70, 2) & 0x3) == 0
    assert (_read_cfg_word(b1.config, 0x70, 2) & 0x3) == 0
    assert (_read_cfg_word(gpu.config, 0x70, 2) & 0x3) == 0

    # Sibling 02:00.1 HD Audio is reachable via read_pci_identity and base_class=0x04.
    audio_id = read_pci_identity(fabric, PciBdf(2, 0, 1))
    assert audio_id.base_class == 0x04
    audio_ep = open_pci_endpoint(fabric, base_class=0x04, vendor_id=0x10DE)
    assert audio_ep.bdf == PciBdf(2, 0, 1)


class _RefusedCardError(Exception):
    pass


@pytest.mark.parametrize("cold", [True, False])
def test_a_refused_endpoint_is_never_written_and_the_bridges_are_put_back(*, cold: bool) -> None:
    fabric, gpu = _make_nvidia_rtx4090_fabric(cold=cold)
    audio = fabric.segments["gpu_slot"][(0, 1)]
    initial = fabric.snapshot_all()
    seen: list[tuple[PciBdf, PciIdentity]] = []

    def refuse(bdf: PciBdf, identity: PciIdentity) -> None:
        seen.append((bdf, identity))
        # The bridges are routed to the card by now, and the card has not been touched.
        assert not any(target in (gpu, audio) for target, *_ in fabric.writes)
        raise _RefusedCardError

    with pytest.raises(_RefusedCardError):
        open_pci_endpoint(fabric, check_endpoint=refuse)

    assert seen == [
        (PciBdf(2, 0, 0), PciIdentity(0x10DE, 0x2684, revision_id=0xA1, class_code=0x030000)),
    ]
    assert fabric.writes, "the walk programs the bridges before the card is found"
    assert not any(target in (gpu, audio) for target, *_ in fabric.writes)
    # Bus numbers, windows and command registers are all as they were found, and the BAR1
    # size the card came with is still the one it has.
    assert fabric.snapshot_all() == initial
    assert (_read_cfg_word(gpu.config, 0x110, 4) >> 8) & 0x3F == 8


def test_an_accepted_endpoint_is_checked_once_and_then_configured() -> None:
    fabric, _gpu = _make_nvidia_rtx4090_fabric()
    seen: list[tuple[PciBdf, PciIdentity]] = []

    endpoint = open_pci_endpoint(
        fabric, check_endpoint=lambda bdf, identity: seen.append((bdf, identity))
    )

    assert seen == [(endpoint.bdf, endpoint.identity)]
    assert endpoint.bar(1).size == 32 << 30


@pytest.mark.parametrize("cold", [True, False])
def test_amd_navi_two_level_switch_aspm_and_endpoint_helpers(*, cold: bool) -> None:
    fabric, gpu = _make_amd_navi_switch_fabric(cold=cold)

    bars_via_setup = setup_pci_bars(fabric)
    endpoint = open_pci_endpoint(fabric)

    assert endpoint.bdf == PciBdf(4, 0, 0)
    assert (
        endpoint.bars
        == bars_via_setup
        == (
            PciBarInfo(
                index=0,
                base=PCI_PREFETCH_MEMORY_BASE,
                size=8 << 30,
                prefetch=True,
                is_64bit=True,
            ),
            PciBarInfo(
                index=2,
                base=PCI_PREFETCH_MEMORY_BASE + (8 << 30),
                size=256 << 20,
                prefetch=True,
                is_64bit=True,
            ),
            PciBarInfo(
                index=5,
                base=PCI_MEMORY_BASE,
                size=512 << 10,
                prefetch=False,
                is_64bit=False,
            ),
        )
    )
    for seg_name in ("root", "b1", "b2", "b3"):
        bridge = fabric.segments[seg_name][(0, 0)]
        assert isinstance(bridge, _SimBridge)
        assert bridge.subordinate_bus == 4
        assert (_read_cfg_word(bridge.config, 0x70, 2) & 0x3) == 0
    assert (_read_cfg_word(gpu.config, 0x70, 2) & 0x3) == 0

    with pytest.raises(PciBarNotFoundError):
        endpoint.bar(1)
    with pytest.raises(FrozenInstanceError):
        setattr(endpoint, "bdf", PciBdf(0, 0, 0))  # noqa: B010

    mmio5 = endpoint.bar_mmio(5)
    assert isinstance(mmio5, MmioRegion)
    mmio5.write_u32(0x10, 0xDEAD_BEEF)
    assert mmio5.read_u32(0x10) == 0xDEAD_BEEF

    vram0 = endpoint.bar_memory(0)
    assert isinstance(vram0, BarMemory)
    vram0.write(3, b"\x11\x22\x33\x44\x55")
    assert vram0.read(3, 5) == b"\x11\x22\x33\x44\x55"

    assert endpoint.config_read(0x00, 2) == 0x1002
    endpoint.config_write(0x3C, 0x0B, 1)
    assert endpoint.config_read(0x3C, 1) == 0x0B

    other = _SimPciFabric(fabric.segments)
    rebound = endpoint.with_session(other)
    assert rebound.session is other
    assert rebound.bdf == endpoint.bdf
    with rebound:
        pass


def test_single_function_device_does_not_scan_nonzero_functions() -> None:
    ep0 = _SimEndpoint()
    _init_header(ep0, _HeaderSpec(vendor_id=0x10DE, device_id=0x1111, class_code=0x010802))
    ghost_fn1 = _SimEndpoint()
    _init_header(ghost_fn1, _HeaderSpec(vendor_id=0x10DE, device_id=0x2684, class_code=0x030000))
    fabric = _SimPciFabric(
        {
            "root": {(0, 0): _make_bridge("slot")},
            "slot": {(0, 0): ep0, (0, 1): ghost_fn1},
        }
    )
    initial = fabric.snapshot_all()

    with pytest.raises(PciTopologyError):
        open_pci_endpoint(fabric)

    assert fabric.snapshot_all() == initial


def test_dead_end_switch_branch_is_restored_while_gpu_branch_remains_routed() -> None:
    nvme = _SimEndpoint()
    _init_header(nvme, _HeaderSpec(vendor_id=0x144D, device_id=0xA80A, class_code=0x010802))

    gpu = _SimEndpoint(bar_sizes={0: 16 << 20}, bar_flags={0: 0x0})
    _init_header(gpu, _HeaderSpec(vendor_id=0x1002, device_id=0x7590, class_code=0x030000))

    dead_port = _make_bridge(
        "nvme_bus",
        buses=(2, 3, 3),
        command=0x03,
        aspm_link_ctrl=0x0043,
    )
    _write_cfg_word(dead_port.config, 0x20, 0x2000, 2)
    _write_cfg_word(dead_port.config, 0x22, 0x2FFF, 2)
    dead_port_before = dead_port.snapshot()

    gpu_port = _make_bridge("gpu_bus", buses=(0, 0, 0), command=0x00)

    fabric = _SimPciFabric(
        {
            "root": {(0, 0): _make_bridge("sw_up", buses=(0, 1, 5), command=7)},
            "sw_up": {(0, 0): _make_bridge("sw_internal", buses=(1, 2, 5), command=7)},
            "sw_internal": {(0, 0): dead_port, (1, 0): gpu_port},
            "nvme_bus": {(0, 0): nvme},
            "gpu_bus": {(0, 0): gpu},
        }
    )

    endpoint = open_pci_endpoint(fabric)

    assert endpoint.bdf == PciBdf(bus=4, device=0, function=0)
    assert dead_port.snapshot() == dead_port_before
    assert (gpu_port.secondary_bus, gpu_port.subordinate_bus) == (4, 4)


def test_cyclic_warm_bridge_is_renumbered_without_looping() -> None:
    gpu = _SimEndpoint(bar_sizes={0: 4 << 20}, bar_flags={0: 0x0})
    _init_header(gpu, _HeaderSpec(vendor_id=0x10DE, device_id=0x2684, class_code=0x030000))

    # Downstream bridge at bus 1 has corrupt warm secondary=1 (self-cycle back to bus 1).
    b0 = _make_bridge("link1", buses=(0, 1, 4), command=0x07)
    b1_cyclic = _make_bridge("gpu_slot", buses=(1, 1, 4), command=0x07)
    fabric = _SimPciFabric(
        {
            "root": {(0, 0): b0},
            "link1": {(0, 0): b1_cyclic},
            "gpu_slot": {(0, 0): gpu},
        }
    )

    endpoint = open_pci_endpoint(fabric)

    assert endpoint.bdf == PciBdf(bus=2, device=0, function=0)
    assert (b0.secondary_bus, b0.subordinate_bus) == (1, 2)
    assert (b1_cyclic.secondary_bus, b1_cyclic.subordinate_bus) == (2, 2)


def test_warm_upstream_gap_allocates_monotonic_bus_and_preserves_higher_warm_sibling() -> None:
    gpu = _SimEndpoint(bar_sizes={0: 4 << 20}, bar_flags={0: 0x0})
    _init_header(gpu, _HeaderSpec(vendor_id=0x1002, device_id=0x7590, class_code=0x030000))
    nvme = _SimEndpoint()
    _init_header(nvme, _HeaderSpec(vendor_id=0x144D, device_id=0xA80A, class_code=0x010802))

    # Root bridge is warm at secondary=2 (leaving bus 1 unused). Child port 0 is cold (0,0,0)
    # and must allocate secondary >= 3 (never bus 1 < parent secondary=2). Child port 1 is warm
    # at (2, 5, 6), so root subordinate must remain >= 6 while gpu_port tightens to (3, 3).
    root = _make_bridge("sw_internal", buses=(0, 2, 6), command=0x07)
    gpu_port = _make_bridge("gpu_slot", buses=(0, 0, 0), command=0x00)
    nvme_port = _make_bridge("nvme_slot", buses=(2, 5, 6), command=0x07)
    fabric = _SimPciFabric(
        {
            "root": {(0, 0): root},
            "sw_internal": {(0, 0): gpu_port, (1, 0): nvme_port},
            "gpu_slot": {(0, 0): gpu},
            "nvme_slot": {(0, 0): nvme},
        }
    )

    endpoint = open_pci_endpoint(fabric)

    assert endpoint.bdf == PciBdf(bus=3, device=0, function=0)
    assert (gpu_port.secondary_bus, gpu_port.subordinate_bus) == (3, 3)
    assert (nvme_port.secondary_bus, nvme_port.subordinate_bus) == (5, 6)
    assert (root.secondary_bus, root.subordinate_bus) == (2, 6)
    assert read_pci_identity(fabric, PciBdf(5, 0, 0)).vendor_id == 0x144D


def test_bridge_depth_exceeding_16_hops_raises_topology_error_and_rolls_back() -> None:
    segments: dict[str, dict[tuple[int, int], _SimFunction]] = {}
    hop_count = MAX_PCI_BRIDGE_DEPTH + 1
    for depth in range(hop_count):
        seg_name = "root" if depth == 0 else f"seg_{depth}"
        next_seg = f"seg_{depth + 1}"
        segments[seg_name] = {(0, 0): _make_bridge(next_seg)}
    gpu = _SimEndpoint(bar_sizes={0: 4 << 20}, bar_flags={0: 0x0})
    _init_header(gpu, _HeaderSpec(vendor_id=0x1002, device_id=0x7590, class_code=0x030000))
    segments[f"seg_{hop_count}"] = {(0, 0): gpu}

    fabric = _SimPciFabric(segments)
    initial = fabric.snapshot_all()

    with pytest.raises(PciTopologyError, match="depth"):
        open_pci_endpoint(fabric)

    assert fabric.snapshot_all() == initial


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("num_bars_zero", "num_bars|BAR count"),
        ("num_bars_seven", "num_bars|BAR count"),
        ("truncated_entry", "Truncated"),
        ("duplicate_bar", "Duplicate"),
        ("bar_index_oob", "BAR index"),
        ("io_bar_target", "I/O|memory BAR"),
        ("upper_64bit_target", "primary|upper|BAR1"),
        ("no_usable_32bit_size", "usable"),
    ],
)
def test_malformed_multi_entry_rebar_capabilities_raise_and_roll_back(
    case: str,
    match: str,
) -> None:
    gpu = _SimEndpoint(
        bar_sizes={0: 16 << 20, 2: 4 << 20, 4: 0x100},
        bar_flags={0: 0xC, 2: 0x0, 4: 0x1},
    )
    _init_header(gpu, _HeaderSpec(vendor_id=0x1002, device_id=0x7590, class_code=0x030000))
    for slot, flags in gpu.bar_flags.items():
        _write_cfg_word(gpu.config, _BAR0_OFF + 4 * slot, flags, 4)

    if case == "num_bars_zero":
        _install_rebar(gpu, 0x100, ((0, 1 << 8, 8),), num_bars_override=0)
    elif case == "num_bars_seven":
        _install_rebar(gpu, 0x100, ((0, 1 << 8, 8),), num_bars_override=7)
    elif case == "truncated_entry":
        # Chain 0x100 -> 0xFF0 (num_bars=3): entry k=2 CTRL at 0x1008 exceeds 0xFFC.
        _write_cfg_word(gpu.config, 0x100, 0x1234 | (0xFF0 << 20), 4)
        _install_rebar(
            gpu,
            0xFF0,
            ((0, 1 << 8, 8), (2, 1 << 2, 2), (3, 1 << 2, 2)),
        )
    elif case == "duplicate_bar":
        _install_rebar(gpu, 0x100, ((0, 1 << 8, 8), (0, 1 << 9, 8)))
    elif case == "bar_index_oob":
        _install_rebar(gpu, 0x100, ((6, 1 << 2, 2),))
    elif case == "io_bar_target":
        _install_rebar(gpu, 0x100, ((4, 1 << 2, 2),))
    elif case == "upper_64bit_target":
        _install_rebar(gpu, 0x100, ((1, 1 << 2, 2),))
    elif case == "no_usable_32bit_size":
        # BAR2 is 32-bit non-prefetchable; bit 12 is 4 GiB (> 2 GiB limit).
        _install_rebar(gpu, 0x100, ((2, 1 << 12, 2),))

    fabric = _SimPciFabric(
        {
            "root": {(0, 0): _make_bridge("gpu_bus")},
            "gpu_bus": {(0, 0): gpu},
        }
    )
    initial = fabric.snapshot_all()

    with pytest.raises(PciCapabilityError, match=match):
        open_pci_endpoint(fabric)

    assert fabric.snapshot_all() == initial


def test_rebar_masks_sizes_above_2gib_for_32bit_and_1tib_for_64bit() -> None:
    gpu = _SimEndpoint(
        bar_sizes={0: 256 << 20, 2: 16 << 20},
        bar_flags={0: 0xC, 2: 0x0},
    )
    _init_header(gpu, _HeaderSpec(vendor_id=0x1002, device_id=0x7590, class_code=0x030000))
    for slot, flags in gpu.bar_flags.items():
        _write_cfg_word(gpu.config, _BAR0_OFF + 4 * slot, flags, 4)
    # BAR0 (64-bit prefetch): supports 1 TiB (bit 20) and 2 TiB (bit 21) -> caps to 1 TiB (bit 20).
    # BAR2 (32-bit non-prefetch): supports 2 GiB (bit 11) and 4 GiB (bit 12) -> caps to 2 GiB (11).
    _install_rebar(
        gpu,
        0x100,
        (
            (0, (1 << 20) | (1 << 21), 8),
            (2, (1 << 11) | (1 << 12), 4),
        ),
    )
    fabric = _SimPciFabric(
        {
            "root": {(0, 0): _make_bridge("gpu_bus")},
            "gpu_bus": {(0, 0): gpu},
        }
    )

    endpoint = open_pci_endpoint(fabric)

    assert endpoint.bar(0).size == 1 << 40
    assert endpoint.bar(2).size == 1 << 31


def test_cold_boot_endpoint_failure_rolls_back_before_unrouting_bridges() -> None:
    fabric, gpu = _make_amd_navi_switch_fabric(cold=True)
    # Pre-seed non-zero endpoint COMMAND and BAR base registers before cold-boot bridge walk.
    _write_cfg_word(gpu.config, 0x04, 0x05, 1)
    _write_cfg_word(gpu.config, 0x10, 0xE000_000C, 4)
    _write_cfg_word(gpu.config, 0x14, 0x0000_0001, 4)
    initial = fabric.snapshot_all()

    # Fail the final PCI_COMMAND = 0x07 enable write on bus 4.
    # Because _SimPciFabric raises UR (0b001) on any config write to an unrouted bus,
    # rollback succeeds without PciRollbackError ONLY if endpoint ReBAR, BARs, ASPM, and
    # original COMMAND (0x05) are all restored BEFORE upstream bridges 3->2->1->0 are unrouted.
    fabric.fail_write = (4, 0, 0, 0x04, 0x07)

    with pytest.raises(PcieCompletionError) as caught:
        open_pci_endpoint(fabric)

    assert caught.value.completion_status == _CA
    assert fabric.snapshot_all() == initial
    assert gpu.bar_sizes[0] == 256 << 20
    assert gpu.bar_sizes[2] == 2 << 20


def test_invalid_pci_bdf_and_filter_bounds_raise_pci_config_error() -> None:
    with pytest.raises(PciConfigError):
        PciBdf(bus=256, device=0, function=0)
    with pytest.raises(PciConfigError):
        PciBdf(bus=0, device=32, function=0)
    with pytest.raises(PciConfigError):
        PciBdf(bus=0, device=0, function=8)
    with pytest.raises(PciConfigError):
        PciBdf(bus=0, device=0, function=0, domain=-1)

    fabric, _ = _make_nvidia_rtx4090_fabric()
    with pytest.raises(PciConfigError):
        open_pci_endpoint(fabric, base_class=0x100)
    with pytest.raises(PciConfigError):
        open_pci_endpoint(fabric, vendor_id=0x1_0000)
    with pytest.raises(PciConfigError):
        open_pci_endpoint(fabric, device_id=-1)


def test_pci_link_health_gtps_table_degradation_flags_and_immutability() -> None:
    expected_gtps = {1: 2.5, 2: 5.0, 3: 8.0, 4: 16.0, 5: 32.0}
    for gen, gtps in expected_gtps.items():
        healthy = PciLinkHealth(
            current_speed=gen,
            max_speed=gen,
            current_width=16,
            max_width=16,
        )
        assert healthy.current_gtps == gtps
        assert healthy.max_gtps == gtps
        assert healthy.speed_degraded is False
        assert healthy.width_degraded is False

    degraded = PciLinkHealth(current_speed=3, max_speed=4, current_width=4, max_width=16)
    assert (degraded.current_gtps, degraded.max_gtps) == (8.0, 16.0)
    assert degraded.speed_degraded is True
    assert degraded.width_degraded is True

    unknown = PciLinkHealth(current_speed=0, max_speed=6, current_width=4, max_width=4)
    assert unknown.current_gtps is None
    assert unknown.max_gtps is None
    assert unknown.speed_degraded is True
    assert unknown.width_degraded is False
    assert not hasattr(degraded, "__dict__")
    with pytest.raises(FrozenInstanceError):
        setattr(degraded, "current_width", 16)  # noqa: B010


def test_read_pci_link_health_walks_capability_chain_and_endpoint_helper() -> None:
    fabric, gpu = _make_amd_navi_switch_fabric(cold=True)
    # Chain 0x34 -> 0x50 (PM Cap ID 0x01) -> 0x68 (PCIe Cap ID 0x10) -> 0x00.
    gpu.config[0x34] = 0x50
    gpu.config[0x50] = 0x01
    gpu.config[0x51] = 0x68
    gpu.config[0x68] = 0x10
    gpu.config[0x69] = 0x00
    # LNKCAP at 0x68 + 0x0C = 0x74: max_speed=4 (Gen4), max_width=16 (x16).
    _write_cfg_word(gpu.config, 0x74, 0x0041_0000 | (16 << 4) | 4, 4)
    # LNKSTA at 0x68 + 0x12 = 0x7A: current_speed=4 (Gen4), current_width=4 (x4).
    _write_cfg_word(gpu.config, 0x7A, 0x1000 | (4 << 4) | 4, 2)
    _write_cfg_word(gpu.config, 0x78, 0x0043, 2)

    endpoint = open_pci_endpoint(fabric)

    expected = PciLinkHealth(current_speed=4, max_speed=4, current_width=4, max_width=16)
    assert read_pci_link_health(fabric, endpoint.bdf) == expected
    assert endpoint.read_link_health() == expected
    assert expected.current_gtps == 16.0
    assert expected.max_gtps == 16.0
    assert expected.speed_degraded is False
    assert expected.width_degraded is True


@pytest.mark.parametrize(
    "case",
    [
        "empty_pointer",
        "no_pcie_cap",
        "capability_loop",
        "pointer_below_0x40",
        "unreadable_0xff",
        "truncated_pcie_cap",
    ],
)
def test_read_pci_link_health_rejects_missing_looping_invalid_or_truncated_capabilities(
    case: str,
) -> None:
    fabric, gpu = _make_amd_navi_switch_fabric(cold=False)
    bdf = PciBdf(4, 0, 0)
    if case == "empty_pointer":
        gpu.config[0x34] = 0x00
    elif case == "no_pcie_cap":
        gpu.config[0x34] = 0x50
        gpu.config[0x50] = 0x01
        gpu.config[0x51] = 0x00
    elif case == "capability_loop":
        gpu.config[0x34] = 0x60
        gpu.config[0x60] = 0x01
        gpu.config[0x61] = 0x70
        gpu.config[0x70] = 0x05
        gpu.config[0x71] = 0x60
    elif case == "pointer_below_0x40":
        gpu.config[0x34] = 0x20
    elif case == "unreadable_0xff":
        bdf = PciBdf(4, 3, 0)
    elif case == "truncated_pcie_cap":
        gpu.config[0x34] = 0xF0
        gpu.config[0xF0] = 0x10
        gpu.config[0xF1] = 0x00

    with pytest.raises(PciCapabilityError):
        read_pci_link_health(fabric, bdf)


def test_open_records_the_bridge_path_and_rebinding_keeps_it() -> None:
    fabric, _gpu = _make_amd_navi_switch_fabric(cold=True)

    endpoint = open_pci_endpoint(fabric)

    assert endpoint.bridge_bdfs
    assert [bdf.bus for bdf in endpoint.bridge_bdfs] == list(range(len(endpoint.bridge_bdfs)))
    assert all(bdf.bus < endpoint.bdf.bus for bdf in endpoint.bridge_bdfs)
    assert endpoint.bridge_bdfs[-1].bus == endpoint.bdf.bus - 1
    rebound = endpoint.with_session(fabric)
    assert rebound.bridge_bdfs == endpoint.bridge_bdfs

    # The recorded path is what telemetry walks: one hop per bridge plus the endpoint.
    telemetry = endpoint.read_telemetry()
    assert [hop.bdf for hop in telemetry.fabric.hops] == [*endpoint.bridge_bdfs, endpoint.bdf]
    assert telemetry.fabric.hops[-1].is_bridge is False
    assert telemetry.bridge is None
    assert telemetry.bridge_unavailable_reason is not None
    assert telemetry.fabric.rebar_sizes_mib


def test_pcie_link_speed_enum_decodes_known_and_unknown_generations() -> None:
    assert PcieLinkSpeed.from_pcie(3) is PcieLinkSpeed.GEN3
    assert PcieLinkSpeed.GEN3 == 3
    assert PcieLinkSpeed.GEN3.gtps == 8.0
    assert PcieLinkSpeed.GEN5.gtps == 32.0
    assert PcieLinkSpeed.from_pcie(0) is PcieLinkSpeed.UNKNOWN
    assert PcieLinkSpeed.UNKNOWN.gtps is None
    assert PcieLinkSpeed.from_pcie(6) is PcieLinkSpeed.UNKNOWN
