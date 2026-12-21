from dataclasses import FrozenInstanceError
from typing import TYPE_CHECKING

import pytest
from typing_extensions import override

import chestnut_runtime.amd_tlb as amd_tlb_module
from chestnut_runtime import (
    GC_HW_ID,
    MMHUB_HW_ID,
    MP0_HW_ID,
    MP1_HW_ID,
    NBIF_HW_ID,
    AmdDiscovery,
    AmdTlbStateError,
    AmdTlbTimeoutError,
    IpInstance,
    IpVersion,
    PciBarInfo,
    flush_gc_tlb,
    flush_mm_tlb,
    read_vmid0_state,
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
_NBIF_BASE2 = 0x0008_0000
_AM_BOOT_VERSION = 0xA000000D
_DWORD_SIZE = 4
_ROOT_BASE = 0x0000_0123_4567_0001
_VM_CNTL = 0x0180_0007
_HDP_TARGET = 0x0009_0000
_CID2_INITIAL = 0x0030_0001
_CID2_INVALIDATE = 0x0200_0000

_MM_START_OFFSET = 1519
_MM_END_OFFSET = 1551
_MM_BASE_OFFSET = 1487
_MM_CNTL_OFFSET = 1380
_GC_START_OFFSET = 5807
_GC_END_OFFSET = 5839
_GC_BASE_OFFSET = 5775
_GC_CNTL_OFFSET = 5668
_HDP_REMAP_OFFSET = 301
_GC_REQ_OFFSET = 5720
_GC_ACK_OFFSET = 5738
_MM_SEM_OFFSET = 1414
_MM_REQ_OFFSET = 1432
_MM_ACK_OFFSET = 1450
_MM_CID2_OFFSET = 1280

_Event = tuple[str, int, int]
_StateLayout = tuple[str, int, int]

_STATE_LAYOUT: tuple[_StateLayout, ...] = (
    ("scratch_reg5", (_GC_BASE1 + 8261) * 4, 0x0001_2000),
    ("scratch_reg6", (_GC_BASE1 + 8262) * 4, 0),
    ("scratch_reg7", (_GC_BASE1 + 8263) * 4, _AM_BOOT_VERSION),
    ("grbm_status", (_GC_BASE0 + 3492) * 4, 1),
    ("cp_status", (_GC_BASE0 + 3904) * 4, 0),
    ("gc_protection_fault_status", (_GC_BASE0 + 5584) * 4, 0),
    ("mm_protection_fault_status", (_MMHUB_BASE0 + 1264) * 4, 0),
    ("psp_sos_status", (_MP0_BASE0 + 145) * 4, 0x0001_0000),
    ("smu_message", (_MP1_BASE1 + 130) * 4, 0x42),
    ("smu_parameter", (_MP1_BASE1 + 146) * 4, 0x1234_5678),
    ("smu_response", (_MP1_BASE1 + 154) * 4, 1),
)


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
            _ip(NBIF_HW_ID, IpVersion(6, 3, 1), (0, 0, _NBIF_BASE2)),
        ),
        arch="gfx1200",
    )


def _bars() -> tuple[PciBarInfo, ...]:
    return (PciBarInfo(5, _BAR5_BASE, _BAR5_SIZE, prefetch=False, is_64bit=False),)


def _offset(ip_base: int, register_offset: int) -> int:
    return (ip_base + register_offset) * 4


def _vm_layout() -> tuple[tuple[int, int], ...]:
    return (
        (_offset(_MMHUB_BASE0, _MM_START_OFFSET), 0),
        (_offset(_MMHUB_BASE0, _MM_START_OFFSET + 1), 2),
        (_offset(_MMHUB_BASE0, _MM_END_OFFSET), 0xFFFFFFFF),
        (_offset(_MMHUB_BASE0, _MM_END_OFFSET + 1), 7),
        (_offset(_MMHUB_BASE0, _MM_BASE_OFFSET), _ROOT_BASE & 0xFFFFFFFF),
        (_offset(_MMHUB_BASE0, _MM_BASE_OFFSET + 1), _ROOT_BASE >> 32),
        (_offset(_MMHUB_BASE0, _MM_CNTL_OFFSET), _VM_CNTL),
        (_offset(_GC_BASE0, _GC_START_OFFSET), 0),
        (_offset(_GC_BASE0, _GC_START_OFFSET + 1), 2),
        (_offset(_GC_BASE0, _GC_END_OFFSET), 0xFFFFFFFF),
        (_offset(_GC_BASE0, _GC_END_OFFSET + 1), 7),
        (_offset(_GC_BASE0, _GC_BASE_OFFSET), _ROOT_BASE & 0xFFFFFFFF),
        (_offset(_GC_BASE0, _GC_BASE_OFFSET + 1), _ROOT_BASE >> 32),
        (_offset(_GC_BASE0, _GC_CNTL_OFFSET), _VM_CNTL),
    )


def _vm_values() -> dict[int, int]:
    return {_BAR5_BASE + offset: value for offset, value in _vm_layout()}


def _state_values() -> dict[int, int]:
    return {_BAR5_BASE + offset: value for _, offset, value in _STATE_LAYOUT}


def _flush_values() -> dict[int, int]:
    values = _state_values()
    values.update(
        {
            _BAR5_BASE + _offset(_NBIF_BASE2, _HDP_REMAP_OFFSET): _HDP_TARGET,
            _BAR5_BASE + _offset(_MMHUB_BASE0, _MM_SEM_OFFSET): 0,
            _BAR5_BASE + _offset(_MMHUB_BASE0, _MM_ACK_OFFSET): 0,
            _BAR5_BASE + _offset(_MMHUB_BASE0, _MM_CID2_OFFSET): _CID2_INITIAL,
        }
    )
    return values


class _FakeSession(StubPciTransport):
    def __init__(
        self,
        values: dict[int, int],
        *,
        read_sequences: dict[int, list[int]] | None = None,
    ) -> None:
        self.values = values.copy()
        self.read_sequences = {
            address: sequence.copy() for address, sequence in (read_sequences or {}).items()
        }
        self.events: list[_Event] = []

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
        self.values[address] = value


def _session(fake: _FakeSession) -> "PciTransport":
    return fake


def _read(address: int) -> _Event:
    return ("read", _BAR5_BASE + address, _DWORD_SIZE)


def _write(address: int, value: int) -> _Event:
    return ("write", _BAR5_BASE + address, value)


def _state_events() -> list[_Event]:
    return [_read(offset) for _, offset, _ in _STATE_LAYOUT]


def _hdp_events() -> list[_Event]:
    return [
        _read(_offset(_NBIF_BASE2, _HDP_REMAP_OFFSET)),
        _write(_HDP_TARGET, 0),
    ]


def _flush(fake: _FakeSession, *, timeout: float = 1.0) -> None:
    flush_mm_tlb(_session(fake), _discovery(), bars=_bars(), timeout=timeout)


def test_vmid0_readback_uses_exact_discovered_addresses_and_no_writes() -> None:
    fake = _FakeSession(_vm_values())

    state = read_vmid0_state(_session(fake), _discovery(), bars=_bars())

    assert fake.events == [_read(offset) for offset, _ in _vm_layout()]
    expected_start = 0x200000000
    expected_end = 0x7FFFFFFFF
    assert state.mm_start_pfn == state.gc_start_pfn == expected_start
    assert state.mm_end_pfn == state.gc_end_pfn == expected_end
    assert state.mm_base == state.gc_base == _ROOT_BASE
    assert state.mm_cntl == state.gc_cntl == _VM_CNTL
    assert not hasattr(state, "__dict__")
    with pytest.raises(FrozenInstanceError):
        setattr(state, "mm_base", 0)  # noqa: B010 - verify runtime immutability


@pytest.mark.parametrize(
    ("offset", "value", "match"),
    [
        (_offset(_MMHUB_BASE0, _MM_START_OFFSET + 1), 3, "START PFN"),
        (_offset(_GC_BASE0, _GC_END_OFFSET + 1), 6, "END PFN"),
        (_offset(_MMHUB_BASE0, _MM_BASE_OFFSET), _ROOT_BASE & 0xFFFFFFFE, "valid bit"),
        (_offset(_MMHUB_BASE0, _MM_CNTL_OFFSET), 0x0180_0001, "depth 3"),
        (_offset(_GC_BASE0, _GC_CNTL_OFFSET), 0x0180_0017, "block size 0"),
        (
            _offset(_GC_BASE0, _GC_BASE_OFFSET),
            (_ROOT_BASE & 0xFFFFFFFF) + 2,
            "state disagree",
        ),
    ],
)
def test_vmid0_readback_rejects_unexpected_or_disagreeing_state(
    offset: int,
    value: int,
    match: str,
) -> None:
    values = _vm_values()
    values[_BAR5_BASE + offset] = value
    fake = _FakeSession(values)

    with pytest.raises(AmdTlbStateError, match=match):
        read_vmid0_state(_session(fake), _discovery(), bars=_bars())

    assert all(operation == "read" for operation, _, _ in fake.events)


def test_flush_exact_sequence_addresses_values_and_cid2_readback() -> None:
    sem_address = _BAR5_BASE + _offset(_MMHUB_BASE0, _MM_SEM_OFFSET)
    ack_address = _BAR5_BASE + _offset(_MMHUB_BASE0, _MM_ACK_OFFSET)
    fake = _FakeSession(
        _flush_values(),
        read_sequences={sem_address: [0, 1], ack_address: [0, 1]},
    )

    _flush(fake)

    expected = _state_events() + _hdp_events()
    expected.extend(
        [
            _read(_offset(_MMHUB_BASE0, _MM_SEM_OFFSET)),
            _read(_offset(_MMHUB_BASE0, _MM_SEM_OFFSET)),
            _write(_offset(_MMHUB_BASE0, _MM_REQ_OFFSET), 0x00F80001),
            _read(_offset(_MMHUB_BASE0, _MM_ACK_OFFSET)),
            _read(_offset(_MMHUB_BASE0, _MM_ACK_OFFSET)),
            _write(_offset(_MMHUB_BASE0, _MM_SEM_OFFSET), 0),
            _read(_offset(_MMHUB_BASE0, _MM_CID2_OFFSET)),
            _write(
                _offset(_MMHUB_BASE0, _MM_CID2_OFFSET),
                _CID2_INITIAL | _CID2_INVALIDATE,
            ),
            _read(_offset(_MMHUB_BASE0, _MM_CID2_OFFSET)),
        ]
    )
    assert fake.events == expected


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("scratch_reg7", 0),
        ("cp_status", 1),
        ("gc_protection_fault_status", 1),
        ("mm_protection_fault_status", 1),
    ],
)
def test_flush_rejects_non_candidate_busy_or_faulted_state_before_writes(
    field: str,
    value: int,
) -> None:
    values = _flush_values()
    offset = next(offset for name, offset, _ in _STATE_LAYOUT if name == field)
    values[_BAR5_BASE + offset] = value
    fake = _FakeSession(values)

    with pytest.raises(AmdTlbStateError):
        _flush(fake)

    assert fake.events == _state_events()


def test_semaphore_poll_times_out_without_release_or_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sem_address = _BAR5_BASE + _offset(_MMHUB_BASE0, _MM_SEM_OFFSET)
    fake = _FakeSession(_flush_values(), read_sequences={sem_address: [0]})
    times = iter([0.0, 2.0])
    monkeypatch.setattr(amd_tlb_module, "monotonic", lambda: next(times))

    with pytest.raises(AmdTlbTimeoutError, match="ENG17_SEM"):
        _flush(fake)

    assert fake.events == _state_events() + _hdp_events() + [
        _read(_offset(_MMHUB_BASE0, _MM_SEM_OFFSET))
    ]


def test_ack_timeout_releases_acquired_semaphore(monkeypatch: pytest.MonkeyPatch) -> None:
    sem_address = _BAR5_BASE + _offset(_MMHUB_BASE0, _MM_SEM_OFFSET)
    ack_address = _BAR5_BASE + _offset(_MMHUB_BASE0, _MM_ACK_OFFSET)
    fake = _FakeSession(
        _flush_values(),
        read_sequences={sem_address: [1], ack_address: [0]},
    )
    times = iter([0.0, 0.0, 2.0])
    monkeypatch.setattr(amd_tlb_module, "monotonic", lambda: next(times))

    with pytest.raises(AmdTlbTimeoutError, match="ENG17_ACK"):
        _flush(fake)

    expected = _state_events() + _hdp_events()
    expected.extend(
        [
            _read(_offset(_MMHUB_BASE0, _MM_SEM_OFFSET)),
            _write(_offset(_MMHUB_BASE0, _MM_REQ_OFFSET), 0x00F80001),
            _read(_offset(_MMHUB_BASE0, _MM_ACK_OFFSET)),
            _write(_offset(_MMHUB_BASE0, _MM_SEM_OFFSET), 0),
        ]
    )
    assert fake.events == expected


@pytest.mark.parametrize("timeout", [0.0, -1.0, float("inf"), float("nan")])
def test_flush_rejects_unbounded_or_invalid_timeouts(timeout: float) -> None:
    fake = _FakeSession(_flush_values())

    with pytest.raises(AmdTlbStateError, match="finite and positive"):
        _flush(fake, timeout=timeout)

    assert fake.events == []


def test_gc_flush_uses_hdp_req_and_bounded_ack_without_sem_or_cid2() -> None:
    ack_address = _BAR5_BASE + _offset(_GC_BASE0, _GC_ACK_OFFSET)
    fake = _FakeSession(_flush_values(), read_sequences={ack_address: [0, 1]})

    flush_gc_tlb(_session(fake), _discovery(), bars=_bars())

    expected = _state_events() + _hdp_events()
    expected.extend(
        [
            _write(_offset(_GC_BASE0, _GC_REQ_OFFSET), 0x00F80001),
            _read(_offset(_GC_BASE0, _GC_ACK_OFFSET)),
            _read(_offset(_GC_BASE0, _GC_ACK_OFFSET)),
        ]
    )
    assert fake.events == expected


def test_gc_ack_timeout_has_no_semaphore_or_cid2_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ack_address = _BAR5_BASE + _offset(_GC_BASE0, _GC_ACK_OFFSET)
    fake = _FakeSession(_flush_values(), read_sequences={ack_address: [0]})
    times = iter([0.0, 2.0])
    monkeypatch.setattr(amd_tlb_module, "monotonic", lambda: next(times))

    with pytest.raises(AmdTlbTimeoutError, match="GCVM_INVALIDATE_ENG17_ACK"):
        flush_gc_tlb(_session(fake), _discovery(), bars=_bars())

    assert fake.events == _state_events() + _hdp_events() + [
        _write(_offset(_GC_BASE0, _GC_REQ_OFFSET), 0x00F80001),
        _read(_offset(_GC_BASE0, _GC_ACK_OFFSET)),
    ]


def test_flush_gc_tlb_require_idle_false_skips_state_snapshot() -> None:
    values = _flush_values()
    values[_BAR5_BASE + (_GC_BASE0 + 3904) * 4] = 1
    ack_address = _BAR5_BASE + _offset(_GC_BASE0, _GC_ACK_OFFSET)
    fake = _FakeSession(values, read_sequences={ack_address: [1]})

    flush_gc_tlb(_session(fake), _discovery(), bars=_bars(), require_idle=False)

    assert fake.events == [
        *_hdp_events(),
        _write(_offset(_GC_BASE0, _GC_REQ_OFFSET), 0x00F80001),
        _read(_offset(_GC_BASE0, _GC_ACK_OFFSET)),
    ]
    busy = _FakeSession(values, read_sequences={ack_address: [1]})
    with pytest.raises(AmdTlbStateError, match="idle CP"):
        flush_gc_tlb(_session(busy), _discovery(), bars=_bars())


def test_flush_mm_tlb_require_idle_false_skips_state_snapshot() -> None:
    values = _flush_values()
    values[_BAR5_BASE + (_GC_BASE0 + 3904) * 4] = 1
    sem_address = _BAR5_BASE + _offset(_MMHUB_BASE0, _MM_SEM_OFFSET)
    ack_address = _BAR5_BASE + _offset(_MMHUB_BASE0, _MM_ACK_OFFSET)
    fake = _FakeSession(values, read_sequences={sem_address: [1], ack_address: [1]})

    flush_mm_tlb(_session(fake), _discovery(), bars=_bars(), require_idle=False)

    assert fake.events == [
        *_hdp_events(),
        _read(_offset(_MMHUB_BASE0, _MM_SEM_OFFSET)),
        _write(_offset(_MMHUB_BASE0, _MM_REQ_OFFSET), 0x00F80001),
        _read(_offset(_MMHUB_BASE0, _MM_ACK_OFFSET)),
        _write(_offset(_MMHUB_BASE0, _MM_SEM_OFFSET), 0),
        _read(_offset(_MMHUB_BASE0, _MM_CID2_OFFSET)),
        _write(_offset(_MMHUB_BASE0, _MM_CID2_OFFSET), _CID2_INITIAL | _CID2_INVALIDATE),
        _read(_offset(_MMHUB_BASE0, _MM_CID2_OFFSET)),
    ]
    busy = _FakeSession(values, read_sequences={sem_address: [1], ack_address: [1]})
    with pytest.raises(AmdTlbStateError, match="idle CP"):
        flush_mm_tlb(_session(busy), _discovery(), bars=_bars())
