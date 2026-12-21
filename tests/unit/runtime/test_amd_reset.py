import struct
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from typing_extensions import override

import chestnut_runtime.amd_reset as amd_reset_module
from chestnut_runtime import (
    GC_HW_ID,
    MMHUB_HW_ID,
    MP0_HW_ID,
    MP1_HW_ID,
    AmdDiscovery,
    AmdGfxError,
    AmdGfxHealth,
    AmdGfxReadiness,
    AmdResetStateError,
    FirmwareImage,
    FirmwareKind,
    IpInstance,
    IpVersion,
    PciBarInfo,
    parse_firmware,
    reset_amd_mec,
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
_U32_MASK = 0xFFFFFFFF
_UNIMPLEMENTED_REGISTER = 0xFFFFFFFF

_INITIAL_GRBM = 0x0000_05A5
_ME_CONTROL_INITIAL = 0xA500_0000
_MEC_CONTROL_INITIAL = 0xC000_0010
_PFP_ENTRY = 0x0000_0011_2345_6780
_ME_ENTRY = 0x0000_0022_3456_7890
_MEC_ENTRY = 0x0000_0033_4567_89A0
_PFP_RESET = 1 << 18
_ME_RESET = 1 << 20
_MEC_RESET = 1 << 16
_MEC_ACTIVE = 1 << 26
_MEC_HALT = 1 << 30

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
    ("grbm_gfx_control", _offset(_GC_BASE1, 2304), _INITIAL_GRBM),
    ("rlc_bootload_status", _offset(_GC_BASE1, 20092), 1 << 31),
    ("cp_hqd_active", _offset(_GC_BASE0, 8107), 0),
    ("cp_mec_rs64_control", _offset(_GC_BASE1, 10500), _MEC_CONTROL_INITIAL),
    ("grbm_status", _offset(_GC_BASE0, 3492), 0),
    ("cp_status", _offset(_GC_BASE0, 3904), 0),
    ("pfp_program_counter_start_lo", _offset(_GC_BASE0, 7748), 0),
    ("pfp_program_counter_start_hi", _offset(_GC_BASE0, 7769), 0),
    ("me_program_counter_start_lo", _offset(_GC_BASE0, 7749), 0),
    ("me_program_counter_start_hi", _offset(_GC_BASE0, 7801), 0),
    ("mec_program_counter_start_lo", _offset(_GC_BASE1, 10496), 0),
    ("mec_program_counter_start_hi", _offset(_GC_BASE1, 10552), 0),
)

_GRBM_OFFSET = _offset(_GC_BASE1, 2304)
_ME_CNTL_OFFSET = _offset(_GC_BASE1, 2051)
_MEC_CNTL_OFFSET = _offset(_GC_BASE1, 10500)


def _ip(hw_id: int, version: IpVersion, bases: tuple[int, ...]) -> IpInstance:
    return IpInstance(die=0, hw_id=hw_id, instance=0, version=version, bases=bases)


def _discovery() -> AmdDiscovery:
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
        arch="gfx1200",
    )


def _bars() -> tuple[PciBarInfo, ...]:
    return (PciBarInfo(5, _BAR5_BASE, _BAR5_SIZE, prefetch=False, is_64bit=False),)


def _image(kind: FirmwareKind, entry: int) -> FirmwareImage:
    blob = bytearray(280)
    struct.pack_into(
        "<IIHHHHIIII",
        blob,
        0,
        len(blob),
        60,
        2,
        0,
        12,
        0,
        0,
        24,
        256,
        0,
    )
    struct.pack_into(
        "<IIIIIII",
        blob,
        32,
        0,
        16,
        256,
        8,
        272,
        entry & _U32_MASK,
        entry >> 32,
    )
    return parse_firmware(kind, bytes(blob))


def _firmware() -> tuple[FirmwareImage, FirmwareImage, FirmwareImage]:
    return (
        _image(FirmwareKind.PFP, _PFP_ENTRY),
        _image(FirmwareKind.ME, _ME_ENTRY),
        _image(FirmwareKind.MEC, _MEC_ENTRY),
    )


class _FakeSession(StubPciTransport):
    def __init__(
        self,
        values: dict[int, int],
        *,
        read_sequences: dict[int, list[int]] | None = None,
        fail_writes: frozenset[int] = frozenset(),
    ) -> None:
        self.values = values.copy()
        self.read_sequences = {
            address: sequence.copy() for address, sequence in (read_sequences or {}).items()
        }
        self.fail_writes = fail_writes
        self.events: list[_Event] = []
        self.write_count = 0

    @override
    def pcie_mem_read(self, address: int, size: int) -> bytes:
        self.events.append(("read", address, size))
        assert size == _DWORD_SIZE
        sequence = self.read_sequences.get(address)
        value = self.values[address] if sequence is None else sequence.pop(0)
        return value.to_bytes(_DWORD_SIZE, "little")

    @override
    def pcie_mem_write(self, address: int, data: "ReadableBuffer") -> None:
        raw = self._to_bytes(data)
        assert len(raw) == _DWORD_SIZE
        value = int.from_bytes(raw, "little")
        self.events.append(("write", address, value))
        self.write_count += 1
        if self.write_count in self.fail_writes:
            msg = f"injected write {self.write_count}"
            raise RuntimeError(msg)
        self.values[address] = value


def _values() -> dict[int, int]:
    layout = _STATE_LAYOUT + _GFX_LAYOUT
    values = {_BAR5_BASE + offset: value for _, offset, value in layout}
    values[_BAR5_BASE + _ME_CNTL_OFFSET] = _ME_CONTROL_INITIAL
    return values


def _session(fake: _FakeSession) -> "PciTransport":
    return fake


def _read(offset: int) -> _Event:
    return ("read", _BAR5_BASE + offset, _DWORD_SIZE)


def _write(offset: int, value: int) -> _Event:
    return ("write", _BAR5_BASE + offset, value)


def _events(layout: tuple[_LayoutEntry, ...]) -> list[_Event]:
    return [_read(offset) for _, offset, _ in layout]


def _reset(
    fake: _FakeSession,
    images: tuple[FirmwareImage, FirmwareImage, FirmwareImage] | None = None,
) -> AmdGfxHealth:
    pfp, me, mec = _firmware() if images is None else images
    return reset_amd_mec(
        _session(fake),
        _discovery(),
        pfp=pfp,
        me=me,
        mec=mec,
        bars=_bars(),
    )


def _entry_writes(entry: int, lo_offset: int, hi_offset: int) -> list[_Event]:
    dword = entry >> 2
    return [
        _write(lo_offset, dword & _U32_MASK),
        _write(hi_offset, (dword >> 32) & _U32_MASK),
    ]


def _expected_reset_events() -> list[_Event]:
    expected = _events(_STATE_LAYOUT) + _events(_GFX_LAYOUT)
    expected.append(_write(_GRBM_OFFSET, 0))
    expected.extend(_entry_writes(_PFP_ENTRY, _offset(_GC_BASE0, 7748), _offset(_GC_BASE0, 7769)))
    expected.extend(
        [
            _write(_GRBM_OFFSET, 0),
            _read(_ME_CNTL_OFFSET),
            _write(_ME_CNTL_OFFSET, _ME_CONTROL_INITIAL | _PFP_RESET),
            _read(_ME_CNTL_OFFSET),
            _write(_ME_CNTL_OFFSET, _ME_CONTROL_INITIAL),
            _write(_GRBM_OFFSET, 0),
        ]
    )
    expected.extend(_entry_writes(_ME_ENTRY, _offset(_GC_BASE0, 7749), _offset(_GC_BASE0, 7801)))
    expected.extend(
        [
            _write(_GRBM_OFFSET, 0),
            _read(_ME_CNTL_OFFSET),
            _write(_ME_CNTL_OFFSET, _ME_CONTROL_INITIAL | _ME_RESET),
            _read(_ME_CNTL_OFFSET),
            _write(_ME_CNTL_OFFSET, _ME_CONTROL_INITIAL),
            _write(_GRBM_OFFSET, 1 << 2),
        ]
    )
    expected.extend(_entry_writes(_MEC_ENTRY, _offset(_GC_BASE1, 10496), _offset(_GC_BASE1, 10552)))
    expected.extend(
        [
            _write(_GRBM_OFFSET, 0),
            _read(_MEC_CNTL_OFFSET),
            _write(_MEC_CNTL_OFFSET, _MEC_CONTROL_INITIAL | _MEC_RESET),
            _read(_MEC_CNTL_OFFSET),
            _write(_MEC_CNTL_OFFSET, _MEC_CONTROL_INITIAL),
            _read(_MEC_CNTL_OFFSET),
            _write(
                _MEC_CNTL_OFFSET,
                (_MEC_CONTROL_INITIAL | _MEC_ACTIVE) & ~(_MEC_RESET | _MEC_HALT),
            ),
            _write(_GRBM_OFFSET, _INITIAL_GRBM),
        ]
    )
    expected.extend(_events(_GFX_LAYOUT))
    return expected


def test_exact_reset_sequence_entries_selection_settle_and_health(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeSession(_values())
    sleeps: list[float] = []
    monkeypatch.setattr(amd_reset_module, "sleep", sleeps.append)

    health = _reset(fake)

    assert fake.events == _expected_reset_events()
    assert sleeps == [0.05]
    assert health.reset_readiness is AmdGfxReadiness.READY
    assert health.grbm_gfx_control == _INITIAL_GRBM
    assert health.pfp_entry_address == _PFP_ENTRY
    assert health.me_entry_address == _ME_ENTRY
    assert health.mec_entry_address == _MEC_ENTRY
    assert health.cp_mec_rs64_control == _MEC_ACTIVE | 0x8000_0010


@pytest.mark.parametrize(
    ("field", "value"),
    [("scratch_reg7", 0), ("scratch_reg6", 1), ("gc_protection_fault_status", 1)],
)
def test_invalid_partial_boot_blocks_all_writes(field: str, value: int) -> None:
    values = _values()
    offset = next(offset for name, offset, _ in _STATE_LAYOUT if name == field)
    values[_BAR5_BASE + offset] = value
    fake = _FakeSession(values)

    with pytest.raises(AmdResetStateError, match="valid partial boot"):
        _reset(fake)

    assert fake.events == _events(_STATE_LAYOUT)


@pytest.mark.parametrize(
    ("field", "value", "blocker"),
    [
        ("rlc_bootload_status", 0, "rlc_bootload_incomplete"),
        ("cp_hqd_active", 1, "hqd_active"),
    ],
)
def test_gfx_readiness_blocks_reset_without_dequeue(field: str, value: int, blocker: str) -> None:
    values = _values()
    offset = next(offset for name, offset, _ in _GFX_LAYOUT if name == field)
    values[_BAR5_BASE + offset] = value
    fake = _FakeSession(values)

    with pytest.raises(AmdResetStateError, match=blocker):
        _reset(fake)

    assert fake.events == _events(_STATE_LAYOUT) + _events(_GFX_LAYOUT)


@pytest.mark.parametrize("entry", [None, 3])
def test_invalid_or_missing_firmware_entry_fails_before_device_access(entry: int | None) -> None:
    pfp, me, mec = _firmware()
    fake = _FakeSession(_values())

    with pytest.raises(AmdResetStateError, match="pfp firmware"):
        _reset(fake, (replace(pfp, entry_address=entry), me, mec))

    assert fake.events == []


def test_wrong_firmware_kind_fails_before_device_access() -> None:
    _, me, mec = _firmware()
    fake = _FakeSession(_values())

    with pytest.raises(AmdResetStateError, match="requires pfp firmware"):
        _reset(fake, (_image(FirmwareKind.ME, _PFP_ENTRY), me, mec))

    assert fake.events == []


@pytest.mark.parametrize("fail_writes", [frozenset({7}), frozenset({7, 8})])
def test_failure_restores_grbm_best_effort_without_masking_original(
    fail_writes: frozenset[int],
) -> None:
    fake = _FakeSession(_values(), fail_writes=fail_writes)

    with pytest.raises(RuntimeError, match="injected write 7"):
        _reset(fake)

    assert fake.events[-2:] == [_write(_GRBM_OFFSET, 0), _write(_GRBM_OFFSET, _INITIAL_GRBM)]
    assert fake.write_count == 8


def test_dead_control_read_is_typed_and_restores_selection() -> None:
    control_address = _BAR5_BASE + _ME_CNTL_OFFSET
    fake = _FakeSession(
        _values(),
        read_sequences={control_address: [_UNIMPLEMENTED_REGISTER]},
    )

    with pytest.raises(AmdResetStateError, match=r"CP_PFP_CNTL.*0xFFFFFFFF"):
        _reset(fake)

    assert fake.events[-1] == _write(_GRBM_OFFSET, _INITIAL_GRBM)
    assert fake.values[_BAR5_BASE + _GRBM_OFFSET] == _INITIAL_GRBM
    assert fake.values[control_address] == _ME_CONTROL_INITIAL


def test_post_reset_health_failure_happens_after_selection_restore() -> None:
    rlc_address = _BAR5_BASE + _offset(_GC_BASE1, 20092)
    fake = _FakeSession(
        _values(),
        read_sequences={rlc_address: [1 << 31, _UNIMPLEMENTED_REGISTER]},
    )

    with pytest.raises(AmdGfxError, match="RLC_RLCS_BOOTLOAD_STATUS"):
        _reset(fake)

    assert fake.events[-1] == _read(_offset(_GC_BASE1, 20092))
    assert fake.values[_BAR5_BASE + _GRBM_OFFSET] == _INITIAL_GRBM
