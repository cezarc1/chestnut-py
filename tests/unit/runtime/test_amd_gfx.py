from dataclasses import FrozenInstanceError, replace
from typing import TYPE_CHECKING

import pytest
from typing_extensions import override

import chestnut_runtime.amd_gfx as amd_gfx_module
from chestnut_runtime import (
    GC_HW_ID,
    AmdDiscovery,
    AmdGfxError,
    AmdGfxHealth,
    AmdGfxReadiness,
    AmdGfxResetBlocker,
    IpInstance,
    IpVersion,
    PciBarInfo,
    read_amd_gfx,
)
from tests.unit.runtime import StubPciTransport

if TYPE_CHECKING:
    from chestnut_runtime.usb_session import PciTransport, ReadableBuffer

_BAR5_BASE = 0x1_0000_0000
_BAR5_SIZE = 0x400_0000
_GC_BASE0 = 0x0003_0000
_GC_BASE1 = 0x0004_0000
_UNIMPLEMENTED_REGISTER = 0xFFFFFFFF
_DWORD_SIZE = 4
_EXPECTED_ENTRY = 0x70000

# field name, generated register name, BAR5-relative byte offset, sampled value
_LAYOUT = (
    ("grbm_gfx_control", "GRBM_GFX_CNTL", (_GC_BASE1 + 2304) * 4, 0x0000_01A5),
    (
        "rlc_bootload_status",
        "RLC_RLCS_BOOTLOAD_STATUS",
        (_GC_BASE1 + 20092) * 4,
        0x8000_003F,
    ),
    ("cp_hqd_active", "CP_HQD_ACTIVE", (_GC_BASE0 + 8107) * 4, 0x0000_0002),
    (
        "cp_mec_rs64_control",
        "CP_MEC_RS64_CNTL",
        (_GC_BASE1 + 10500) * 4,
        0x4400_0010,
    ),
    ("grbm_status", "GRBM_STATUS", (_GC_BASE0 + 3492) * 4, 0x7FFF_0001),
    ("cp_status", "CP_STAT", (_GC_BASE0 + 3904) * 4, 0x7FFF_0002),
    (
        "pfp_program_counter_start_lo",
        "CP_PFP_PRGRM_CNTR_START",
        (_GC_BASE0 + 7748) * 4,
        _EXPECTED_ENTRY >> 2,
    ),
    (
        "pfp_program_counter_start_hi",
        "CP_PFP_PRGRM_CNTR_START_HI",
        (_GC_BASE0 + 7769) * 4,
        0,
    ),
    (
        "me_program_counter_start_lo",
        "CP_ME_PRGRM_CNTR_START",
        (_GC_BASE0 + 7749) * 4,
        0x89AB_CDEF,
    ),
    (
        "me_program_counter_start_hi",
        "CP_ME_PRGRM_CNTR_START_HI",
        (_GC_BASE0 + 7801) * 4,
        0x1234_5678,
    ),
    (
        "mec_program_counter_start_lo",
        "CP_MEC_RS64_PRGRM_CNTR_START",
        (_GC_BASE1 + 10496) * 4,
        _EXPECTED_ENTRY >> 2,
    ),
    (
        "mec_program_counter_start_hi",
        "CP_MEC_RS64_PRGRM_CNTR_START_HI",
        (_GC_BASE1 + 10552) * 4,
        0,
    ),
)


def _discovery(
    *,
    arch: str = "gfx1200",
    version: IpVersion | None = None,
) -> AmdDiscovery:
    return AmdDiscovery(
        vram_size=16 << 20,
        discovery_offset=(16 << 20) - (64 << 10),
        version=4,
        base64=True,
        instances=(
            IpInstance(
                die=0,
                hw_id=GC_HW_ID,
                instance=0,
                version=IpVersion(12, 0, 0) if version is None else version,
                bases=(_GC_BASE0, _GC_BASE1),
            ),
        ),
        arch=arch,
    )


def _bars() -> tuple[PciBarInfo, ...]:
    return (PciBarInfo(5, _BAR5_BASE, _BAR5_SIZE, prefetch=False, is_64bit=False),)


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


def _read_health(fake: _FakeSession | None = None) -> AmdGfxHealth:
    target = _FakeSession(_values()) if fake is None else fake
    return read_amd_gfx(_session(target), _discovery(), bars=_bars())


def _register_values(snapshot: AmdGfxHealth) -> tuple[int, ...]:
    return (
        snapshot.grbm_gfx_control,
        snapshot.rlc_bootload_status,
        snapshot.cp_hqd_active,
        snapshot.cp_mec_rs64_control,
        snapshot.grbm_status,
        snapshot.cp_status,
        snapshot.pfp_program_counter_start_lo,
        snapshot.pfp_program_counter_start_hi,
        snapshot.me_program_counter_start_lo,
        snapshot.me_program_counter_start_hi,
        snapshot.mec_program_counter_start_lo,
        snapshot.mec_program_counter_start_hi,
    )


def test_exact_discovered_addresses_raw_values_and_no_writes() -> None:
    fake = _FakeSession(_values())

    snapshot = _read_health(fake)

    assert _register_values(snapshot) == tuple(value for _, _, _, value in _LAYOUT)
    assert fake.reads == [(_BAR5_BASE + offset, 4) for _, _, offset, _ in _LAYOUT]
    assert fake.writes == []
    assert snapshot.grbm_gfx_control == _LAYOUT[0][3]


def test_snapshot_is_frozen_slotted_and_decodes_pc_start_pairs() -> None:
    snapshot = _read_health()

    assert not hasattr(snapshot, "__dict__")
    assert snapshot.pfp_entry_address == _EXPECTED_ENTRY
    assert snapshot.me_entry_address == ((0x1234_5678 << 32) | 0x89AB_CDEF) << 2
    assert snapshot.mec_entry_address == _EXPECTED_ENTRY
    with pytest.raises(FrozenInstanceError):
        setattr(snapshot, "cp_hqd_active", 1)  # noqa: B010 - verify runtime immutability


@pytest.mark.parametrize(
    ("changes", "expected_readiness", "expected_blockers"),
    [
        ({}, AmdGfxReadiness.READY, ()),
        (
            {"rlc_bootload_status": 0x7FFF_FFFF},
            AmdGfxReadiness.NOT_READY,
            (AmdGfxResetBlocker.RLC_BOOTLOAD_INCOMPLETE,),
        ),
        (
            {"cp_hqd_active": 1},
            AmdGfxReadiness.NOT_READY,
            (AmdGfxResetBlocker.HQD_ACTIVE,),
        ),
        (
            {"cp_hqd_active": 3},
            AmdGfxReadiness.NOT_READY,
            (AmdGfxResetBlocker.HQD_ACTIVE,),
        ),
        (
            {"rlc_bootload_status": 0, "cp_hqd_active": 1},
            AmdGfxReadiness.NOT_READY,
            (
                AmdGfxResetBlocker.RLC_BOOTLOAD_INCOMPLETE,
                AmdGfxResetBlocker.HQD_ACTIVE,
            ),
        ),
        (
            {
                "cp_hqd_active": 2,
                "cp_mec_rs64_control": 0x7FFF_FFFF,
                "grbm_status": 0x7FFF_FFFF,
                "cp_status": 0x7FFF_FFFF,
            },
            AmdGfxReadiness.READY,
            (),
        ),
    ],
)
def test_reset_readiness_uses_only_exact_bootload_and_active_bits(
    changes: dict[str, int],
    expected_readiness: AmdGfxReadiness,
    expected_blockers: tuple[AmdGfxResetBlocker, ...],
) -> None:
    snapshot = replace(_read_health(), **changes)

    assert snapshot.reset_readiness is expected_readiness
    assert snapshot.reset_blockers == expected_blockers


@pytest.mark.parametrize("dead_index", range(len(_LAYOUT)))
def test_rejects_every_dead_read_without_later_reads_or_writes(dead_index: int) -> None:
    values = _values()
    _, register_name, dead_offset, _ = _LAYOUT[dead_index]
    values[_BAR5_BASE + dead_offset] = _UNIMPLEMENTED_REGISTER
    fake = _FakeSession(values)

    with pytest.raises(AmdGfxError, match=register_name) as caught:
        _read_health(fake)

    assert f"0x{dead_offset:X}" in str(caught.value)
    assert "0xFFFFFFFF" in str(caught.value)
    assert fake.reads == [(_BAR5_BASE + offset, 4) for _, _, offset, _ in _LAYOUT[: dead_index + 1]]
    assert fake.writes == []


def test_default_entry_point_sets_up_bars_once(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeSession(_values())
    session = _session(fake)
    setup_calls: list[PciTransport] = []

    def fake_setup(target: "PciTransport") -> tuple[PciBarInfo, ...]:
        setup_calls.append(target)
        return _bars()

    monkeypatch.setattr(amd_gfx_module, "setup_pci_bars", fake_setup)
    snapshot = read_amd_gfx(session, _discovery())

    assert setup_calls == [session]
    assert _register_values(snapshot) == tuple(value for _, _, _, value in _LAYOUT)
    assert fake.writes == []


@pytest.mark.parametrize(
    ("discovery", "message"),
    [
        (_discovery(arch="gfx1100"), "requires gfx1200"),
        (_discovery(version=IpVersion(11, 0, 0)), "does not match required 12.0.0"),
    ],
)
def test_unsupported_register_map_fails_before_device_access(
    discovery: AmdDiscovery,
    message: str,
) -> None:
    fake = _FakeSession(_values())

    with pytest.raises(AmdGfxError, match=message):
        read_amd_gfx(_session(fake), discovery, bars=_bars())

    assert fake.reads == []
    assert fake.writes == []


@pytest.mark.parametrize("missing_segment", [0, 1])
def test_missing_discovered_base_fails_without_static_fallback(missing_segment: int) -> None:
    discovery = _discovery()
    gc = discovery.require(GC_HW_ID)
    bases = tuple(base for index, base in enumerate(gc.bases) if index != missing_segment)
    instances = (replace(gc, bases=bases),)
    fake = _FakeSession(_values())

    with pytest.raises(AmdGfxError, match="base segment"):
        read_amd_gfx(
            _session(fake),
            replace(discovery, instances=instances),
            bars=_bars(),
        )

    assert fake.writes == []
