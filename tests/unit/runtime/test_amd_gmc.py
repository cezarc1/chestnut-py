from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from typing_extensions import override

import chestnut_runtime.amd_gmc as amd_gmc_module
from chestnut_runtime import (
    GC_HW_ID,
    MMHUB_HW_ID,
    MP0_HW_ID,
    MP1_HW_ID,
    AmdDiscovery,
    AmdGmcStateError,
    IpInstance,
    IpVersion,
    PciBarInfo,
    init_gc_hub,
)
from tests.unit.runtime import StubPciTransport

if TYPE_CHECKING:
    from chestnut_runtime.usb_session import PciTransport, ReadableBuffer

_BAR5_BASE = 0x1_0000_0000
_BAR5_SIZE = 0x400_0000
_GC_BASE0 = 0x0003_0000
_GC_BASE1 = 0x0004_0000
_MMHUB_BASE0 = 0x0005_0000
_MP0_BASE0 = 0x0006_0000
_MP1_BASE1 = 0x0007_0000
_AM_BOOT_VERSION = 0xA000000D
_DWORD_SIZE = 4
_ROOT = 0x0234_5678_9000

_FB_BASE_REGISTER = 0x0012_3456
_FB_TOP_REGISTER = 0x0065_4321
_FAULT_CNTL2_INITIAL = 0xA5A1_0000
_L1_INITIAL = 0xF000_0820
_L2_INITIAL = 0xA500_0102
_L2_CNTL2_INITIAL = 0x5A5A_5A58

_Event = tuple[str, int, int]
_LayoutEntry = tuple[str, int, int]


def _offset(base: int, register: int) -> int:
    return (base + register) * 4


_STATE_LAYOUT: tuple[_LayoutEntry, ...] = (
    ("scratch_reg5", _offset(_GC_BASE1, 8261), 0),
    ("scratch_reg6", _offset(_GC_BASE1, 8262), 0),
    ("scratch_reg7", _offset(_GC_BASE1, 8263), _AM_BOOT_VERSION),
    ("grbm_status", _offset(_GC_BASE0, 3492), 0),
    ("cp_status", _offset(_GC_BASE0, 3904), 0),
    ("gc_protection_fault_status", _offset(_GC_BASE0, 5584), 0),
    ("mm_protection_fault_status", _offset(_MMHUB_BASE0, 1264), 0),
    ("psp_sos_status", _offset(_MP0_BASE0, 145), 0),
    ("smu_message", _offset(_MP1_BASE1, 130), 0),
    ("smu_parameter", _offset(_MP1_BASE1, 146), 0),
    ("smu_response", _offset(_MP1_BASE1, 154), 0),
)

_GFX_LAYOUT: tuple[_LayoutEntry, ...] = (
    ("grbm_gfx_control", _offset(_GC_BASE1, 2304), 0xA5A5),
    ("rlc_bootload_status", _offset(_GC_BASE1, 20092), 0),
    ("cp_hqd_active", _offset(_GC_BASE0, 8107), 0),
    ("cp_mec_rs64_control", _offset(_GC_BASE1, 10500), 0),
    ("grbm_status", _offset(_GC_BASE0, 3492), 0),
    ("cp_status", _offset(_GC_BASE0, 3904), 0),
    ("pfp_program_counter_start_lo", _offset(_GC_BASE0, 7748), 0),
    ("pfp_program_counter_start_hi", _offset(_GC_BASE0, 7769), 0),
    ("me_program_counter_start_lo", _offset(_GC_BASE0, 7749), 0),
    ("me_program_counter_start_hi", _offset(_GC_BASE0, 7801), 0),
    ("mec_program_counter_start_lo", _offset(_GC_BASE1, 10496), 0),
    ("mec_program_counter_start_hi", _offset(_GC_BASE1, 10552), 0),
)

_CONTROL_LAYOUT: tuple[_LayoutEntry, ...] = (
    ("fb_base", _offset(_MMHUB_BASE0, 1364), _FB_BASE_REGISTER),
    ("fb_top", _offset(_MMHUB_BASE0, 1365), _FB_TOP_REGISTER),
    ("fault_cntl2", _offset(_GC_BASE0, 5581), _FAULT_CNTL2_INITIAL),
    ("l1_cntl", _offset(_GC_BASE0, 5659), _L1_INITIAL),
    ("l2_cntl", _offset(_GC_BASE0, 5572), _L2_INITIAL),
    ("l2_cntl2", _offset(_GC_BASE0, 5573), _L2_CNTL2_INITIAL),
)


def _ip(hw_id: int, version: IpVersion, bases: tuple[int, ...]) -> IpInstance:
    return IpInstance(die=0, hw_id=hw_id, instance=0, version=version, bases=bases)


def _discovery(*, arch: str = "gfx1200", gc_version: IpVersion | None = None) -> AmdDiscovery:
    return AmdDiscovery(
        vram_size=16 << 20,
        discovery_offset=(16 << 20) - (64 << 10),
        version=4,
        base64=True,
        instances=(
            _ip(
                GC_HW_ID,
                IpVersion(12, 0, 0) if gc_version is None else gc_version,
                (_GC_BASE0, _GC_BASE1),
            ),
            _ip(MMHUB_HW_ID, IpVersion(4, 1, 0), (_MMHUB_BASE0,)),
            _ip(MP0_HW_ID, IpVersion(14, 0, 2), (_MP0_BASE0,)),
            _ip(MP1_HW_ID, IpVersion(13, 0, 0), (0x0001_0000, _MP1_BASE1)),
        ),
        arch=arch,
    )


def _bars() -> tuple[PciBarInfo, ...]:
    return (PciBarInfo(5, _BAR5_BASE, _BAR5_SIZE, prefetch=False, is_64bit=False),)


class _FakeSession(StubPciTransport):
    def __init__(self, values: dict[int, int]) -> None:
        self.values = values.copy()
        self.events: list[_Event] = []

    @override
    def pcie_mem_read(self, address: int, size: int) -> bytes:
        self.events.append(("read", address, size))
        assert size == _DWORD_SIZE
        return self.values[address].to_bytes(_DWORD_SIZE, "little")

    @override
    def pcie_mem_write(self, address: int, data: "ReadableBuffer") -> None:
        raw = self._to_bytes(data)
        assert len(raw) == _DWORD_SIZE
        value = int.from_bytes(raw, "little")
        self.events.append(("write", address, value))
        self.values[address] = value


def _values() -> dict[int, int]:
    layout = _STATE_LAYOUT + _GFX_LAYOUT + _CONTROL_LAYOUT
    return {_BAR5_BASE + offset: value for _, offset, value in layout}


def _session(fake: _FakeSession) -> "PciTransport":
    return fake


def _read(register_offset: int) -> _Event:
    return ("read", _BAR5_BASE + register_offset, _DWORD_SIZE)


def _write(register_offset: int, value: int) -> _Event:
    return ("write", _BAR5_BASE + register_offset, value)


def _events(layout: tuple[_LayoutEntry, ...]) -> list[_Event]:
    return [_read(register_offset) for _, register_offset, _ in layout]


def _pair(register_offset: int, value: int) -> list[_Event]:
    return [
        _write(register_offset, value & 0xFFFFFFFF),
        _write(register_offset + 4, value >> 32),
    ]


def _expected_init_events() -> list[_Event]:
    expected = _events(_STATE_LAYOUT) + _events(_GFX_LAYOUT)
    expected.extend(_events(_CONTROL_LAYOUT[:2]))
    expected.extend(
        [
            _write(_offset(_GC_BASE0, 5656), 0),
            _write(_offset(_GC_BASE0, 5655), 0x00FF_FFFF),
            _write(_offset(_GC_BASE0, 5654), 0),
            _write(_offset(_GC_BASE0, 5657), 0x048D_1580),
            _write(_offset(_GC_BASE0, 5658), 0x1950_C840),
        ]
    )
    expected.extend(_pair(_offset(_GC_BASE0, 5544), 1))
    expected.extend(_pair(_offset(_GC_BASE0, 5588), 2))
    expected.extend(
        [
            _read(_offset(_GC_BASE0, 5581)),
            _write(_offset(_GC_BASE0, 5581), 0xA5A5_0000),
            _read(_offset(_GC_BASE0, 5659)),
            _write(_offset(_GC_BASE0, 5659), 0xF000_1859),
            _read(_offset(_GC_BASE0, 5572)),
            _write(_offset(_GC_BASE0, 5572), 0xA408_0801),
            _read(_offset(_GC_BASE0, 5573)),
            _write(_offset(_GC_BASE0, 5573), 0x5A5A_5A5B),
            _write(_offset(_GC_BASE0, 5574), 0x8013_0009),
            _write(_offset(_GC_BASE0, 5597), 1),
            _write(_offset(_GC_BASE0, 5603), 0x3FE0),
        ]
    )
    expected.extend(_pair(_offset(_GC_BASE0, 5807), 0x200000000))
    expected.extend(_pair(_offset(_GC_BASE0, 5839), 0x7FFFFFFFF))
    expected.extend(_pair(_offset(_GC_BASE0, 5775), _ROOT | 1))
    expected.append(_write(_offset(_GC_BASE0, 5668), 0x01FF_FC07))
    expected.extend(_pair(_offset(_GC_BASE0, 5591), 0xFFFFFFFFF))
    expected.extend(_pair(_offset(_GC_BASE0, 5593), 0))
    expected.extend(_pair(_offset(_GC_BASE0, 5595), 0))
    for engine in range(18):
        expected.extend(_pair(_offset(_GC_BASE0, 5739 + engine * 2), 0x1FFFFFFFFF))
    return expected


def test_init_exact_gc_sequence_addresses_values_and_order() -> None:
    fake = _FakeSession(_values())

    result = init_gc_hub(_session(fake), _discovery(), _ROOT, bars=_bars())

    assert result is None
    assert fake.events == _expected_init_events()
    writes = [event for event in fake.events if event[0] == "write"]
    assert len(writes) == 65
    mm_write_events = [
        event
        for event in writes
        if _BAR5_BASE + _MMHUB_BASE0 * 4 <= event[1] < _BAR5_BASE + _MP0_BASE0 * 4
    ]
    assert mm_write_events == []


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("scratch_reg7", 0, "idle partial boot"),
        ("cp_status", 1, "idle CP state"),
        ("gc_protection_fault_status", 1, "idle partial boot"),
        ("mm_protection_fault_status", 1, "idle partial boot"),
    ],
)
def test_state_gate_rejects_before_any_write(field: str, value: int, match: str) -> None:
    values = _values()
    register_offset = next(offset for name, offset, _ in _STATE_LAYOUT if name == field)
    values[_BAR5_BASE + register_offset] = value
    fake = _FakeSession(values)

    with pytest.raises(AmdGmcStateError, match=match):
        init_gc_hub(_session(fake), _discovery(), _ROOT, bars=_bars())

    assert fake.events == _events(_STATE_LAYOUT)


def test_active_selected_hqd_rejects_before_aperture_reads_or_writes() -> None:
    values = _values()
    hqd_offset = next(offset for name, offset, _ in _GFX_LAYOUT if name == "cp_hqd_active")
    values[_BAR5_BASE + hqd_offset] = 1
    fake = _FakeSession(values)

    with pytest.raises(AmdGmcStateError, match="no active selected HQD"):
        init_gc_hub(_session(fake), _discovery(), _ROOT, bars=_bars())

    assert fake.events == _events(_STATE_LAYOUT) + _events(_GFX_LAYOUT)


@pytest.mark.parametrize("root", [-0x1000, 1, 1 << 44])
def test_invalid_root_fails_before_device_access(root: int) -> None:
    fake = _FakeSession(_values())

    with pytest.raises(AmdGmcStateError, match="root physical address"):
        init_gc_hub(_session(fake), _discovery(), root, bars=_bars())

    assert fake.events == []


@pytest.mark.parametrize(
    ("discovery", "match"),
    [
        (_discovery(arch="gfx1100"), "requires gfx1200"),
        (_discovery(gc_version=IpVersion(11, 0, 0)), "does not match required 12.0.0"),
    ],
)
def test_unsupported_register_map_fails_before_device_access(
    discovery: AmdDiscovery,
    match: str,
) -> None:
    fake = _FakeSession(_values())

    with pytest.raises(AmdGmcStateError, match=match):
        init_gc_hub(_session(fake), discovery, _ROOT, bars=_bars())

    assert fake.events == []


def test_missing_discovered_base_fails_before_writes() -> None:
    discovery = _discovery()
    gc = discovery.require(GC_HW_ID)
    fake = _FakeSession(_values())

    with pytest.raises(AmdGmcStateError, match="base segment 0"):
        init_gc_hub(
            _session(fake),
            replace(discovery, instances=(replace(gc, bases=()), *discovery.instances[1:])),
            _ROOT,
            bars=_bars(),
        )

    assert fake.events == []


def test_default_entry_point_sets_up_bars_once(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeSession(_values())
    session = _session(fake)
    setup_calls: list[PciTransport] = []

    def fake_setup(target: "PciTransport") -> tuple[PciBarInfo, ...]:
        setup_calls.append(target)
        return _bars()

    monkeypatch.setattr(amd_gmc_module, "setup_pci_bars", fake_setup)
    init_gc_hub(session, _discovery(), _ROOT)

    assert setup_calls == [session]
    assert fake.events == _expected_init_events()
