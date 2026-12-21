import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest
from typing_extensions import override

import chestnut_runtime.amd_queue as amd_queue_module
from chestnut_runtime import (
    AMD_QUEUE_EOP_SIZE,
    AMD_QUEUE_RING_SIZE,
    AMD_QUEUE_VIRTUAL_ADDRESS,
    GC_HW_ID,
    MMHUB_HW_ID,
    MP0_HW_ID,
    MP1_HW_ID,
    NBIF_HW_ID,
    SCRATCH_PHYSICAL_BASE,
    AmdDiscovery,
    AmdQueueController,
    AmdQueueStateError,
    AmdQueueTimeoutError,
    BlockState,
    FakePageTableMemory,
    HdpFlush,
    IpInstance,
    IpVersion,
    MmioRegion,
    PciBarInfo,
    QueueAddresses,
    RegisterWrite,
    TLSFAllocator,
    clear_amd_gc_protection_fault,
    encode_nop,
    finalize_amd_state,
    plan_amd_scratch_carve_out,
    plan_mqd,
)
from chestnut_runtime.amd_page_tables import PAGE_TABLE_ENTRIES, PAGE_TABLE_SIZE
from tests.unit.runtime import StubPciTransport

if TYPE_CHECKING:
    from chestnut_pci.usb_session import ReadableBuffer

_BAR0_BASE = 0x1_0000_0000
_BAR2_BASE = 0x2_0000_0000
_BAR5_BASE = 0x3_0000_0000
_VRAM_SIZE = 128 << 20
_GC_BASE0 = 0x0003_0000
_GC_BASE1 = 0x0004_0000
_MMHUB_BASE0 = 0x0005_0000
_MP0_BASE0 = 0x0006_0000
_MP1_BASE1 = 0x0007_0000
_NBIF_BASE2 = 0x0008_0000
_HDP_TARGET = 0x0009_0000
_ROOT = 0x1000
_COMPLETION_VALUE = 0x1234ABCD

_GRBM_OFFSET = 0x900
_ACTIVE_OFFSET = 0x1FAB
_DEQUEUE_OFFSET = 0x1FC1
_SPI_RESET_OFFSET = 0x1F73
_GC_FAULT_CNTL_OFFSET = 5580
_GC_FAULT_STATUS_OFFSET = 5584
_MM_FAULT_STATUS_OFFSET = 1264
_CP_STAT_OFFSET = 3904
_SCRATCH_REG5_OFFSET = 8261
_SCRATCH_REG6_OFFSET = 8262
_SCRATCH_REG7_OFFSET = 8263
_AM_BOOT_VERSION = 0xA000000D
_HDP_REMAP_OFFSET = 301
_DOORBELL_OFFSET = 24
_ME1_SELECTION = 1 << 2

_Event = tuple[str, int, bytes | int]


def _u32(value: int) -> bytes:
    return value.to_bytes(4, "little")


def _u64(value: int) -> bytes:
    return value.to_bytes(8, "little")


def _offset(base: int, register: int) -> int:
    return (base + register) * 4


def _read(address: int, size: int = 4) -> _Event:
    return ("read", address, size)


def _write(address: int, data: bytes) -> _Event:
    return ("write", address, data)


def _ip(hw_id: int, version: IpVersion, bases: tuple[int, ...]) -> IpInstance:
    return IpInstance(die=0, hw_id=hw_id, instance=0, version=version, bases=bases)


class _FakeSession(StubPciTransport):
    def __init__(
        self,
        *,
        complete: bool = True,
        deactivate: bool = True,
        clear_fault: bool = True,
        finalize: bool = True,
    ) -> None:
        self._bytes: dict[int, int] = {}
        self.events: list[_Event] = []
        self.complete = complete
        self.deactivate = deactivate
        self.clear_fault = clear_fault
        self.finalize = finalize
        self.completion_address = 0
        self.active_address = _BAR5_BASE + _offset(_GC_BASE0, _ACTIVE_OFFSET)
        self.dequeue_address = _BAR5_BASE + _offset(_GC_BASE0, _DEQUEUE_OFFSET)
        self.doorbell_address = _BAR2_BASE + _DOORBELL_OFFSET
        self.fault_control_address = _BAR5_BASE + _offset(_GC_BASE0, _GC_FAULT_CNTL_OFFSET)
        self.fault_status_address = _BAR5_BASE + _offset(_GC_BASE0, _GC_FAULT_STATUS_OFFSET)
        self.scratch6_address = _BAR5_BASE + _offset(_GC_BASE1, _SCRATCH_REG6_OFFSET)
        self.store(_BAR5_BASE + _offset(_NBIF_BASE2, _HDP_REMAP_OFFSET), _u32(_HDP_TARGET))

    def store(self, address: int, data: bytes) -> None:
        for offset, value in enumerate(data):
            self._bytes[address + offset] = value

    @override
    def pcie_mem_read(self, address: int, size: int) -> bytes:
        self.events.append(_read(address, size))
        return bytes(self._bytes.get(address + offset, 0) for offset in range(size))

    @override
    def pcie_mem_write(self, address: int, data: "ReadableBuffer") -> None:
        raw = self._to_bytes(data)
        self.events.append(_write(address, raw))
        self.store(address, raw)
        if address == self.doorbell_address and self.complete:
            self.store(self.completion_address, _u32(_COMPLETION_VALUE))
        if address == self.dequeue_address and self.deactivate:
            self.store(self.active_address, _u32(0))
        clears_fault = address == self.fault_control_address and self.clear_fault
        if clears_fault and int.from_bytes(raw, "little") & 1:
            self.store(self.fault_status_address, _u32(0))
        if address == self.scratch6_address and not self.finalize:
            self.store(self.scratch6_address, _u32(1))


@dataclass(slots=True)
class _Harness:
    controller: AmdQueueController
    fake: _FakeSession
    memory: FakePageTableMemory
    allocator: TLSFAllocator
    flushes: list[str]


def _harness(*, complete: bool = True, deactivate: bool = True, gc_flush: bool = True) -> _Harness:
    memory = FakePageTableMemory()
    carve_out = plan_amd_scratch_carve_out(
        memory,
        _ROOT,
        vram_size=_VRAM_SIZE,
        bar0_size=_VRAM_SIZE,
    )
    selected = carve_out.selected_free_range
    allocator = TLSFAllocator(
        selected.size,
        base=selected.physical_address,
        block_size=PAGE_TABLE_SIZE,
    )
    fake = _FakeSession(complete=complete, deactivate=deactivate)
    fake.completion_address = _BAR0_BASE + selected.physical_address + 4 * PAGE_TABLE_SIZE
    bars = (
        PciBarInfo(0, _BAR0_BASE, _VRAM_SIZE, prefetch=True, is_64bit=True),
        PciBarInfo(2, _BAR2_BASE, PAGE_TABLE_SIZE, prefetch=False, is_64bit=False),
        PciBarInfo(5, _BAR5_BASE, 64 << 20, prefetch=False, is_64bit=False),
    )
    vram, doorbell, mmio = (MmioRegion(bar=bar, session=fake) for bar in bars)
    flushes: list[str] = []
    controller = AmdQueueController(
        memory,
        carve_out,
        root_physical_address=_ROOT,
        gc=_ip(GC_HW_ID, IpVersion(12, 0, 0), (_GC_BASE0, _GC_BASE1)),
        nbif=_ip(NBIF_HW_ID, IpVersion(6, 3, 1), (0, 0, _NBIF_BASE2)),
        vram=vram,
        doorbell=doorbell,
        mmio=mmio,
        gc_flush=(lambda: flushes.append("gc")) if gc_flush else None,
        mm_flush=lambda: flushes.append("mm"),
        allocator=allocator,
    )
    return _Harness(controller, fake, memory, allocator, flushes)


def _root_snapshot(memory: FakePageTableMemory) -> tuple[int, ...]:
    return tuple(memory.read_entry(_ROOT, index) for index in range(PAGE_TABLE_ENTRIES))


def _assert_released(harness: _Harness) -> None:
    assert _root_snapshot(harness.memory) == (0,) * PAGE_TABLE_ENTRIES
    assert all(block.state is BlockState.FREE for block in harness.allocator.blocks)


def _expected_activation(addresses: QueueAddresses) -> list[_Event]:
    plan = plan_mqd(addresses, ring_size=AMD_QUEUE_RING_SIZE, eop_size=AMD_QUEUE_EOP_SIZE)
    events: list[_Event] = []
    for operation in plan.operations:
        if isinstance(operation, HdpFlush):
            events.extend(
                (
                    _read(_BAR5_BASE + _offset(_NBIF_BASE2, _HDP_REMAP_OFFSET)),
                    _write(_BAR5_BASE + _HDP_TARGET, _u32(0)),
                )
            )
        else:
            assert isinstance(operation, RegisterWrite)
            base = _GC_BASE1 if operation.base_index else _GC_BASE0
            events.append(
                _write(
                    _BAR5_BASE + _offset(base, operation.offset),
                    _u32(operation.value),
                )
            )
    return events


def test_nop_packet_and_exact_register_ring_doorbell_cleanup_order() -> None:
    harness = _harness()
    selected = SCRATCH_PHYSICAL_BASE
    ring_physical = selected + PAGE_TABLE_SIZE
    pointer_physical = selected + 2 * PAGE_TABLE_SIZE
    eop_physical = selected + 3 * PAGE_TABLE_SIZE
    completion_physical = selected + 4 * PAGE_TABLE_SIZE
    ring_virtual = AMD_QUEUE_VIRTUAL_ADDRESS
    pointer_virtual = ring_virtual + PAGE_TABLE_SIZE
    eop_virtual = pointer_virtual + PAGE_TABLE_SIZE
    completion_virtual = eop_virtual + PAGE_TABLE_SIZE
    addresses = QueueAddresses(
        mqd_mc_address=selected,
        ring_virtual_address=ring_virtual,
        rptr_virtual_address=pointer_virtual,
        wptr_virtual_address=pointer_virtual + 8,
        eop_virtual_address=eop_virtual,
    )
    plan = plan_mqd(addresses, ring_size=AMD_QUEUE_RING_SIZE, eop_size=AMD_QUEUE_EOP_SIZE)
    commands = encode_nop(
        completion_address=completion_virtual,
        completion_value=_COMPLETION_VALUE,
    )

    result = harness.controller.run(timeout=0.5, completion_value=_COMPLETION_VALUE)

    assert commands == (
        0xC0001000,
        0,
        0xC0064900,
        0x0070F514,
        0x22000000,
        completion_virtual & 0xFFFFFFFF,
        completion_virtual >> 32,
        _COMPLETION_VALUE,
        0,
        0,
    )
    expected = [
        _write(_BAR0_BASE + pointer_physical, bytes(16)),
        _write(_BAR0_BASE + completion_physical, _u32(0)),
        _write(_BAR0_BASE + selected, plan.mqd),
        *_expected_activation(addresses),
        _write(_BAR0_BASE + ring_physical, struct.pack("<10I", *commands)),
        _write(_BAR0_BASE + pointer_physical + 8, _u64(len(commands))),
        _write(_BAR2_BASE + _DOORBELL_OFFSET, _u64(len(commands))),
        _read(_BAR0_BASE + completion_physical),
        _write(_BAR5_BASE + _offset(_GC_BASE1, _GRBM_OFFSET), _u32(_ME1_SELECTION)),
        _read(_BAR5_BASE + _offset(_GC_BASE0, _ACTIVE_OFFSET)),
        _write(_BAR5_BASE + _offset(_GC_BASE0, _DEQUEUE_OFFSET), _u32(2)),
        _write(_BAR5_BASE + _offset(_GC_BASE0, _SPI_RESET_OFFSET), _u32(1)),
        _read(_BAR5_BASE + _offset(_GC_BASE0, _ACTIVE_OFFSET)),
        _write(_BAR5_BASE + _offset(_GC_BASE1, _GRBM_OFFSET), _u32(0)),
    ]
    assert harness.fake.events == expected
    assert harness.flushes == ["gc", "mm"] * 5
    assert result.addresses == addresses
    assert result.ring_physical_address == ring_physical
    assert result.pointer_physical_address == pointer_physical
    assert result.eop_physical_address == eop_physical
    assert result.completion_virtual_address == completion_virtual
    assert result.completion_physical_address == completion_physical
    assert result.completion_value == _COMPLETION_VALUE
    assert result.wptr == len(commands)
    assert result.remaining_table_physical_addresses == (_ROOT,)
    assert addresses.ring_virtual_address != ring_physical
    assert addresses.rptr_virtual_address != pointer_physical
    assert completion_virtual != completion_physical
    assert all(
        selected <= address < selected + 5 * PAGE_TABLE_SIZE
        for address in (
            selected,
            ring_physical,
            pointer_physical,
            eop_physical,
            completion_physical,
        )
    )
    assert not any(
        event[0] == "read"
        and event[1] in {_BAR0_BASE + pointer_physical, _BAR0_BASE + pointer_physical + 8}
        for event in harness.fake.events
    )
    _assert_released(harness)


def test_optional_gc_flush_preserves_mm_only_mapping_lifecycle() -> None:
    harness = _harness(gc_flush=False)

    harness.controller.run(timeout=0.5, completion_value=_COMPLETION_VALUE)

    assert harness.flushes == ["mm"] * 5
    _assert_released(harness)


def test_completion_timeout_still_deactivates_unmaps_and_frees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _harness(complete=False)
    times = iter((0.0, 1.0, 2.0))
    monkeypatch.setattr(amd_queue_module, "monotonic", lambda: next(times))

    with pytest.raises(AmdQueueTimeoutError, match=r"NOP completion.*last value"):
        harness.controller.run(timeout=0.5, completion_value=_COMPLETION_VALUE)

    completion_address = _BAR0_BASE + SCRATCH_PHYSICAL_BASE + 4 * PAGE_TABLE_SIZE
    pointer_address = _BAR0_BASE + SCRATCH_PHYSICAL_BASE + 2 * PAGE_TABLE_SIZE
    reads = [event for event in harness.fake.events if event[0] == "read"]
    assert reads.count(_read(completion_address)) == 1
    assert not any(event[1] in {pointer_address, pointer_address + 8} for event in reads)
    assert harness.fake.events[-1] == _write(
        _BAR5_BASE + _offset(_GC_BASE1, _GRBM_OFFSET),
        _u32(0),
    )
    assert harness.flushes == ["gc", "mm"] * 5
    _assert_released(harness)


def test_deactivation_timeout_preserves_live_mappings_and_allocations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _harness(deactivate=False)
    times = iter((0.0, 1.0, 2.0))
    monkeypatch.setattr(amd_queue_module, "monotonic", lambda: next(times))

    with pytest.raises(AmdQueueTimeoutError, match=r"did not deactivate"):
        harness.controller.run(timeout=0.5, completion_value=_COMPLETION_VALUE)

    assert any(_root_snapshot(harness.memory))
    assert any(block.state is BlockState.ALLOCATED for block in harness.allocator.blocks)
    assert harness.flushes == ["gc", "mm"]
    assert harness.fake.events[-1] == _write(
        _BAR5_BASE + _offset(_GC_BASE1, _GRBM_OFFSET),
        _u32(0),
    )


@pytest.mark.parametrize("timeout", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_timeout_is_typed_and_has_no_device_side_effects(timeout: float) -> None:
    harness = _harness()

    with pytest.raises(AmdQueueStateError, match=r"timeout.*finite and positive"):
        harness.controller.run(timeout=timeout)

    assert harness.fake.events == []
    assert harness.flushes == []
    _assert_released(harness)


@pytest.mark.parametrize("completion_value", [-1, 0, 1 << 32])
def test_invalid_completion_is_typed_and_has_no_device_side_effects(completion_value: int) -> None:
    harness = _harness()

    with pytest.raises(AmdQueueStateError, match=r"completion value.*nonzero u32"):
        harness.controller.run(completion_value=completion_value)

    assert harness.fake.events == []
    assert harness.flushes == []
    _assert_released(harness)


_GFX_HEALTH_READ_OFFSETS = (
    _offset(_GC_BASE1, 2304),
    _offset(_GC_BASE1, 20092),
    _offset(_GC_BASE0, _ACTIVE_OFFSET),
    _offset(_GC_BASE1, 10500),
    _offset(_GC_BASE0, 3492),
    _offset(_GC_BASE0, _CP_STAT_OFFSET),
    _offset(_GC_BASE0, 7748),
    _offset(_GC_BASE0, 7769),
    _offset(_GC_BASE0, 7749),
    _offset(_GC_BASE0, 7801),
    _offset(_GC_BASE1, 10496),
    _offset(_GC_BASE1, 10552),
)
_GC_FAULT_CONTROL_INITIAL = 0xA5A0
_GC_FAULT_INITIAL = 0x0001_0001
_MM_FAULT_SENTINEL = 0xDEADBEEF


def _recovery_discovery() -> AmdDiscovery:
    return AmdDiscovery(
        vram_size=_VRAM_SIZE,
        discovery_offset=0,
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


def _recovery_session(*, clear_fault: bool = True, fault: int = _GC_FAULT_INITIAL) -> _FakeSession:
    fake = _FakeSession(clear_fault=clear_fault)
    fake.store(fake.fault_status_address, _u32(fault))
    fake.store(fake.fault_control_address, _u32(_GC_FAULT_CONTROL_INITIAL))
    fake.store(
        _BAR5_BASE + _offset(_MMHUB_BASE0, _MM_FAULT_STATUS_OFFSET),
        _u32(_MM_FAULT_SENTINEL),
    )
    return fake


def _recover(fake: _FakeSession) -> None:
    bars = (PciBarInfo(5, _BAR5_BASE, 64 << 20, prefetch=False, is_64bit=False),)
    clear_amd_gc_protection_fault(
        fake,
        _recovery_discovery(),
        bars=bars,
    )


def _health_reads() -> list[_Event]:
    return [_read(_BAR5_BASE + offset) for offset in _GFX_HEALTH_READ_OFFSETS]


def test_gc_fault_recovery_rmw_verifies_gc_and_never_touches_mm() -> None:
    fake = _recovery_session()

    _recover(fake)

    assert fake.events == [
        *_health_reads(),
        _read(fake.fault_status_address),
        _read(fake.fault_control_address),
        _write(fake.fault_control_address, _u32(_GC_FAULT_CONTROL_INITIAL | 1)),
        _read(fake.fault_status_address),
    ]
    mm_fault_address = _BAR5_BASE + _offset(_MMHUB_BASE0, _MM_FAULT_STATUS_OFFSET)
    assert all(event[1] != mm_fault_address for event in fake.events)


@pytest.mark.parametrize(
    ("address", "match"),
    [
        (_BAR5_BASE + _offset(_GC_BASE0, _ACTIVE_OFFSET), "HQD.*inactive"),
        (_BAR5_BASE + _offset(_GC_BASE0, _CP_STAT_OFFSET), "idle CP"),
    ],
)
def test_gc_fault_recovery_guards_block_every_write(address: int, match: str) -> None:
    fake = _recovery_session()
    fake.store(address, _u32(1))

    with pytest.raises(AmdQueueStateError, match=match):
        _recover(fake)

    assert fake.events == _health_reads()
    assert all(event[0] != "write" for event in fake.events)


def test_gc_fault_recovery_requires_a_known_fault() -> None:
    fake = _recovery_session(fault=0)

    with pytest.raises(AmdQueueStateError, match="known nonzero GC protection fault"):
        _recover(fake)

    assert fake.events == [*_health_reads(), _read(fake.fault_status_address)]


def test_gc_fault_recovery_rejects_stuck_status_without_touching_mm() -> None:
    fake = _recovery_session(clear_fault=False)

    with pytest.raises(AmdQueueStateError, match="did not clear"):
        _recover(fake)

    assert fake.events[-3:] == [
        _read(fake.fault_control_address),
        _write(fake.fault_control_address, _u32(_GC_FAULT_CONTROL_INITIAL | 1)),
        _read(fake.fault_status_address),
    ]
    mm_fault_address = _BAR5_BASE + _offset(_MMHUB_BASE0, _MM_FAULT_STATUS_OFFSET)
    assert all(event[1] != mm_fault_address for event in fake.events)


_STATE_READ_OFFSETS = (
    _offset(_GC_BASE1, _SCRATCH_REG5_OFFSET),
    _offset(_GC_BASE1, _SCRATCH_REG6_OFFSET),
    _offset(_GC_BASE1, _SCRATCH_REG7_OFFSET),
    _offset(_GC_BASE0, 3492),
    _offset(_GC_BASE0, _CP_STAT_OFFSET),
    _offset(_GC_BASE0, _GC_FAULT_STATUS_OFFSET),
    _offset(_MMHUB_BASE0, _MM_FAULT_STATUS_OFFSET),
    _offset(_MP0_BASE0, 145),
    _offset(_MP1_BASE1, 130),
    _offset(_MP1_BASE1, 146),
    _offset(_MP1_BASE1, 154),
)


def _state_reads() -> list[_Event]:
    return [_read(_BAR5_BASE + offset) for offset in _STATE_READ_OFFSETS]


def _finalization_session(*, finalize: bool = True) -> _FakeSession:
    fake = _FakeSession(finalize=finalize)
    fake.store(fake.scratch6_address, _u32(1))
    fake.store(_BAR5_BASE + _offset(_GC_BASE1, _SCRATCH_REG7_OFFSET), _u32(_AM_BOOT_VERSION))
    fake.store(_BAR5_BASE + _offset(_GC_BASE1, _SCRATCH_REG5_OFFSET), _u32(0x55AA55AA))
    return fake


def _finalize(fake: _FakeSession) -> None:
    bars = (PciBarInfo(5, _BAR5_BASE, 64 << 20, prefetch=False, is_64bit=False),)
    finalize_amd_state(
        fake,
        _recovery_discovery(),
        bars=bars,
    )


def test_finalize_amd_state_exact_scratch6_write_and_full_verification() -> None:
    fake = _finalization_session()

    _finalize(fake)

    assert fake.events == [
        *_state_reads(),
        *_health_reads(),
        _write(fake.scratch6_address, _u32(0)),
        *_state_reads(),
    ]
    writes = [event for event in fake.events if event[0] == "write"]
    assert writes == [_write(fake.scratch6_address, _u32(0))]


@pytest.mark.parametrize(
    ("address", "value", "match"),
    [
        (_BAR5_BASE + _offset(_GC_BASE0, _CP_STAT_OFFSET), 1, "idle CP"),
        (_BAR5_BASE + _offset(_GC_BASE0, _GC_FAULT_STATUS_OFFSET), 1, "zero GC and MM"),
        (_BAR5_BASE + _offset(_MMHUB_BASE0, _MM_FAULT_STATUS_OFFSET), 1, "zero GC and MM"),
        (_BAR5_BASE + _offset(_GC_BASE1, _SCRATCH_REG7_OFFSET), 0, "AM marker"),
        (_BAR5_BASE + _offset(_GC_BASE1, _SCRATCH_REG6_OFFSET), 0, "nonzero SCRATCH_REG6"),
    ],
)
def test_finalize_amd_state_guards_never_hide_busy_or_faulted_state(
    address: int,
    value: int,
    match: str,
) -> None:
    fake = _finalization_session()
    fake.store(address, _u32(value))

    with pytest.raises(AmdQueueStateError, match=match):
        _finalize(fake)

    assert fake.events == _state_reads()
    assert all(event[0] != "write" for event in fake.events)


def test_finalize_amd_state_active_hqd_blocks_every_write() -> None:
    fake = _finalization_session()
    fake.store(fake.active_address, _u32(1))

    with pytest.raises(AmdQueueStateError, match=r"HQD.*inactive"):
        _finalize(fake)

    assert fake.events == [*_state_reads(), *_health_reads()]
    assert all(event[0] != "write" for event in fake.events)


def test_finalize_amd_state_rejects_failed_boot_state_verification() -> None:
    fake = _finalization_session(finalize=False)

    with pytest.raises(AmdQueueStateError, match="did not reach partial boot"):
        _finalize(fake)

    assert fake.events == [
        *_state_reads(),
        *_health_reads(),
        _write(fake.scratch6_address, _u32(0)),
        *_state_reads(),
    ]
