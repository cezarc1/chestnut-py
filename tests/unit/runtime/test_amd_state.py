from dataclasses import FrozenInstanceError, replace
from typing import TYPE_CHECKING

import pytest
from typing_extensions import override

import chestnut_runtime.amd_state as amd_state_module
from chestnut_runtime import (
    GC_HW_ID,
    MMHUB_HW_ID,
    MP0_HW_ID,
    MP1_HW_ID,
    AmdDiscovery,
    AmdStateError,
    AmdStateSnapshot,
    BootState,
    IpInstance,
    IpVersion,
    MmioBoundsError,
    PciBarInfo,
    read_amd_state,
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
_UNIMPLEMENTED_REGISTER = 0xFFFFFFFF
_DWORD_SIZE = 4

# field name, generated register name, BAR5-relative byte offset, sampled value
_LAYOUT = (
    ("scratch_reg5", "SCRATCH_REG5", (_GC_BASE1 + 8261) * 4, 0x0001_2000),
    ("scratch_reg6", "SCRATCH_REG6", (_GC_BASE1 + 8262) * 4, 0),
    ("scratch_reg7", "SCRATCH_REG7", (_GC_BASE1 + 8263) * 4, _AM_BOOT_VERSION),
    ("grbm_status", "GRBM_STATUS", (_GC_BASE0 + 3492) * 4, 0x0000_0001),
    ("cp_status", "CP_STAT", (_GC_BASE0 + 3904) * 4, 0x0000_0002),
    (
        "gc_protection_fault_status",
        "GCVM_L2_PROTECTION_FAULT_STATUS_LO32",
        (_GC_BASE0 + 5584) * 4,
        0,
    ),
    (
        "mm_protection_fault_status",
        "MMVM_L2_PROTECTION_FAULT_STATUS_LO32",
        (_MMHUB_BASE0 + 1264) * 4,
        0,
    ),
    ("psp_sos_status", "MPASP_SMN_C2PMSG_81", (_MP0_BASE0 + 145) * 4, 0x0001_0000),
    ("smu_message", "MP1_SMN_C2PMSG_66", (_MP1_BASE1 + 130) * 4, 0x0000_0042),
    ("smu_parameter", "MP1_SMN_C2PMSG_82", (_MP1_BASE1 + 146) * 4, 0x1234_5678),
    ("smu_response", "MP1_SMN_C2PMSG_90", (_MP1_BASE1 + 154) * 4, 1),
)


def _ip(hw_id: int, version: IpVersion, bases: tuple[int, ...]) -> IpInstance:
    return IpInstance(die=0, hw_id=hw_id, instance=0, version=version, bases=bases)


def _discovery(*, arch: str = "gfx1200") -> AmdDiscovery:
    return AmdDiscovery(
        vram_size=16 << 20,
        discovery_offset=(16 << 20) - (64 << 10),
        version=4,
        base64=True,
        instances=(
            _ip(GC_HW_ID, IpVersion(12, 0, 0), (_GC_BASE0, _GC_BASE1)),
            _ip(MMHUB_HW_ID, IpVersion(4, 1, 0), (_MMHUB_BASE0,)),
            _ip(MP0_HW_ID, IpVersion(14, 0, 2), (_MP0_BASE0,)),
            _ip(MP1_HW_ID, IpVersion(13, 0, 0), (0x0001_0000, _MP1_BASE1)),
        ),
        arch=arch,
    )


def _bars(*, size: int = _BAR5_SIZE) -> tuple[PciBarInfo, ...]:
    return (PciBarInfo(5, _BAR5_BASE, size, prefetch=False, is_64bit=False),)


class _FakeSession(StubPciTransport):
    def __init__(self, values: dict[int, int]) -> None:
        self.values = values
        self.reads: list[tuple[int, int]] = []
        self.writes: list[tuple[int, bytes]] = []

    @override
    def pcie_mem_read(self, address: int, size: int) -> bytes:
        self.reads.append((address, size))
        assert size == _DWORD_SIZE
        return self.values[address].to_bytes(_DWORD_SIZE, "little")

    @override
    def pcie_mem_write(self, address: int, data: "ReadableBuffer") -> None:
        self.writes.append((address, self._to_bytes(data)))
        msg = f"Unexpected AMD MMIO write at 0x{address:X}"
        raise AssertionError(msg)


def _values() -> dict[int, int]:
    return {_BAR5_BASE + offset: value for _, _, offset, value in _LAYOUT}


def _session(fake: _FakeSession) -> "PciTransport":
    return fake


def _read_state(fake: _FakeSession | None = None) -> AmdStateSnapshot:
    target = _FakeSession(_values()) if fake is None else fake
    return read_amd_state(_session(target), _discovery(), bars=_bars())


def _register_values(snapshot: AmdStateSnapshot) -> tuple[int, ...]:
    return (
        snapshot.scratch_reg5,
        snapshot.scratch_reg6,
        snapshot.scratch_reg7,
        snapshot.grbm_status,
        snapshot.cp_status,
        snapshot.gc_protection_fault_status,
        snapshot.mm_protection_fault_status,
        snapshot.psp_sos_status,
        snapshot.smu_message,
        snapshot.smu_parameter,
        snapshot.smu_response,
    )


def test_exact_discovered_dword_addresses_values_and_no_writes() -> None:
    fake = _FakeSession(_values())

    snapshot = _read_state(fake)

    assert _register_values(snapshot) == tuple(value for _, _, _, value in _LAYOUT)
    assert fake.reads == [(_BAR5_BASE + offset, 4) for _, _, offset, _ in _LAYOUT]
    assert fake.writes == []
    assert snapshot.boot_state is BootState.AM_PARTIAL_BOOT_CANDIDATE


def test_snapshot_is_frozen_slotted_and_has_printable_raw_fields() -> None:
    snapshot = _read_state()

    assert not hasattr(snapshot, "__dict__")
    assert "scratch_reg7=0" not in repr(snapshot)
    assert f"scratch_reg7={_AM_BOOT_VERSION}" in repr(snapshot)
    with pytest.raises(FrozenInstanceError):
        setattr(snapshot, "scratch_reg7", 0)  # noqa: B010 - verify runtime immutability


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"scratch_reg7": 0}, BootState.UNKNOWN),
        ({"scratch_reg7": 0x1234_5678}, BootState.UNKNOWN),
        ({"scratch_reg6": 1}, BootState.AM_DIRTY),
        ({"gc_protection_fault_status": 1}, BootState.AM_DIRTY),
        ({"mm_protection_fault_status": 1}, BootState.AM_DIRTY),
        ({}, BootState.AM_PARTIAL_BOOT_CANDIDATE),
    ],
)
def test_boot_assessment_is_conservative(changes: dict[str, int], expected: BootState) -> None:
    assert replace(_read_state(), **changes).boot_state is expected


@pytest.mark.parametrize("dead_index", range(len(_LAYOUT)))
def test_rejects_every_dead_read_without_later_reads_or_writes(dead_index: int) -> None:
    values = _values()
    _, register_name, dead_offset, _ = _LAYOUT[dead_index]
    values[_BAR5_BASE + dead_offset] = _UNIMPLEMENTED_REGISTER
    fake = _FakeSession(values)

    with pytest.raises(AmdStateError, match=register_name) as caught:
        _read_state(fake)

    assert f"0x{dead_offset:X}" in str(caught.value)
    assert "0xFFFFFFFF" in str(caught.value)
    assert fake.reads == [(_BAR5_BASE + offset, 4) for _, _, offset, _ in _LAYOUT[: dead_index + 1]]
    assert fake.writes == []


def test_small_bar_fails_without_indirect_write_fallback() -> None:
    fake = _FakeSession(_values())

    with pytest.raises(MmioBoundsError):
        read_amd_state(_session(fake), _discovery(), bars=_bars(size=4))

    assert fake.reads == []
    assert fake.writes == []


def test_default_entry_point_sets_up_bars_once(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeSession(_values())
    session = _session(fake)
    setup_calls: list[PciTransport] = []

    def fake_setup(target: "PciTransport") -> tuple[PciBarInfo, ...]:
        setup_calls.append(target)
        return _bars()

    monkeypatch.setattr(amd_state_module, "setup_pci_bars", fake_setup)
    snapshot = read_amd_state(session, _discovery())

    assert setup_calls == [session]
    assert _register_values(snapshot) == tuple(value for _, _, _, value in _LAYOUT)
    assert fake.writes == []


def test_unsupported_architecture_fails_before_any_device_read() -> None:
    fake = _FakeSession(_values())

    with pytest.raises(AmdStateError, match="requires gfx1200"):
        read_amd_state(_session(fake), _discovery(arch="gfx1100"), bars=_bars())

    assert fake.reads == []
    assert fake.writes == []


def test_missing_discovered_scratch_segment_is_an_explicit_error() -> None:
    discovery = _discovery()
    gc = discovery.require(GC_HW_ID)
    instances = tuple(
        replace(ip, bases=ip.bases[:1]) if ip is gc else ip for ip in discovery.instances
    )
    fake = _FakeSession(_values())

    with pytest.raises(AmdStateError, match="base segment 1"):
        read_amd_state(_session(fake), replace(discovery, instances=instances), bars=_bars())

    assert fake.reads == []
    assert fake.writes == []
