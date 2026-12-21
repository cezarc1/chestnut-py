import itertools
import struct
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Generic, TypeVar, cast

import pytest
from typing_extensions import override

import chestnut_runtime.amd_persistent_vector as amd_persistent_vector_module
import chestnut_runtime.amd_queue as amd_queue_module
import chestnut_runtime.amd_vector as amd_vector_module
import chestnut_runtime.amd_wmma as amd_wmma_module
from chestnut_runtime import (
    AMD_QUEUE_EOP_SIZE,
    AMD_QUEUE_RING_SIZE,
    AMD_QUEUE_VIRTUAL_ADDRESS,
    GC_HW_ID,
    NBIF_HW_ID,
    SCRATCH_PHYSICAL_BASE,
    AmdElementwiseOperation,
    AmdKernelImage,
    AmdQueueController,
    AmdQueueStateError,
    AmdQueueTimeoutError,
    AmdVectorController,
    AmdWmmaController,
    DispatchSpec,
    FakePageTableMemory,
    HdpFlush,
    IpInstance,
    IpVersion,
    MmioRegion,
    PciBarInfo,
    QueueAddresses,
    RegisterWrite,
    TLSFAllocator,
    encode_dispatch,
    encode_nop,
    plan_amd_scratch_carve_out,
    plan_mqd,
    write_ring,
)
from chestnut_runtime.amd_page_tables import PAGE_TABLE_SIZE, PageTableManager, leaf_size
from chestnut_runtime.amd_persistent_vector import (
    AMD_PERSISTENT_VECTOR_IMAGE_CAPACITY,
    AMD_PERSISTENT_VECTOR_IMAGE_SLOT_COUNT,
    AMD_PERSISTENT_VECTOR_IMAGE_SLOT_SIZE,
    AMD_PERSISTENT_VECTOR_RING_SIZE,
    AmdPersistentVectorController,
)
from chestnut_runtime.amd_pm4 import encode_timed_dispatch
from chestnut_runtime.amd_vm import AddressSpace, VmLevel
from tests.unit.runtime import StubPciTransport

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from chestnut_pci.usb_session import ReadableBuffer
    from chestnut_runtime.amd_page_tables import MappingRecord

_BAR0_BASE = 0x1_0000_0000
_BAR2_BASE = 0x2_0000_0000
_BAR5_BASE = 0x3_0000_0000
_VRAM_SIZE = 128 << 20
_GC_BASE0 = 0x0003_0000
_GC_BASE1 = 0x0004_0000
_NBIF_BASE2 = 0x0008_0000
_HDP_TARGET = 0x0009_0000
_ROOT = 0x1000
_COMPLETION_VALUE = 0x1234ABCD
_GRBM_OFFSET = 0x900
_ACTIVE_OFFSET = 0x1FAB
_DEQUEUE_OFFSET = 0x1FC1
_SPI_RESET_OFFSET = 0x1F73
_HDP_REMAP_OFFSET = 301
_DOORBELL_OFFSET = 24
_ME1_SELECTION = 1 << 2
_ENTRY_POINT = 0x100
_KERNARG_SIZE = 64
_IMAGE = bytes(range(256)) * 2
_RING_DWORD_COUNT = AMD_QUEUE_RING_SIZE // 4
_LARGE_PAGE_SIZE = 1 << 21
_WMMA_N = 128
_WMMA_LDS_BYTES = 36864
_WMMA_FRAGMENT = 9
_P = PAGE_TABLE_SIZE
_S = SCRATCH_PHYSICAL_BASE
_V = AMD_QUEUE_VIRTUAL_ADDRESS
_MQD = _S
_RING = _S + _P
_POINTER = _S + 2 * _P
_EOP = _S + 3 * _P
_COMPLETION = _S + 4 * _P
_RING_V = _V
_POINTER_V = _V + _P
_EOP_V = _V + 2 * _P
_COMPLETION_V = _V + 3 * _P
_ADDRESSES = QueueAddresses(
    mqd_mc_address=_MQD,
    ring_virtual_address=_RING_V,
    rptr_virtual_address=_POINTER_V,
    wptr_virtual_address=_POINTER_V + 8,
    eop_virtual_address=_EOP_V,
)
_GRBM = _BAR5_BASE + (_GC_BASE1 + _GRBM_OFFSET) * 4
_ACTIVE = _BAR5_BASE + (_GC_BASE0 + _ACTIVE_OFFSET) * 4
_DEQUEUE = _BAR5_BASE + (_GC_BASE0 + _DEQUEUE_OFFSET) * 4
_SPI_RESET = _BAR5_BASE + (_GC_BASE0 + _SPI_RESET_OFFSET) * 4
_HDP_REMAP = _BAR5_BASE + (_NBIF_BASE2 + _HDP_REMAP_OFFSET) * 4
_DOORBELL = _BAR2_BASE + _DOORBELL_OFFSET


@dataclass(frozen=True, slots=True)
class _Layout:
    ring_size: int

    @property
    def ring_dwords(self) -> int:
        return self.ring_size // 4

    @property
    def ring_pages(self) -> list[int]:
        return [_V + offset for offset in range(0, self.ring_size, _P)]

    @property
    def pointer(self) -> int:
        return _RING + self.ring_size

    @property
    def eop(self) -> int:
        return self.pointer + _P

    @property
    def completion(self) -> int:
        return self.eop + _P

    @property
    def pointer_v(self) -> int:
        return _V + self.ring_size

    @property
    def eop_v(self) -> int:
        return self.pointer_v + _P

    @property
    def completion_v(self) -> int:
        return self.eop_v + _P

    @property
    def end_v(self) -> int:
        return self.completion_v + _P

    @property
    def addresses(self) -> QueueAddresses:
        return QueueAddresses(
            mqd_mc_address=_MQD,
            ring_virtual_address=_V,
            rptr_virtual_address=self.pointer_v,
            wptr_virtual_address=self.pointer_v + 8,
            eop_virtual_address=self.eop_v,
        )

    @property
    def mapped(self) -> list[int]:
        return [*self.ring_pages, self.pointer_v, self.eop_v, self.completion_v]

    @property
    def allocated(self) -> list[int]:
        return [_MQD, _RING, self.pointer, self.eop, self.completion]


_SINGLE_USE = _Layout(AMD_QUEUE_RING_SIZE)
_PERSISTENT = _Layout(AmdPersistentVectorController.ring_size)

_Event = tuple[object, ...]


def _u32(value: int) -> bytes:
    return value.to_bytes(4, "little")


def _u64(value: int) -> bytes:
    return value.to_bytes(8, "little")


def _read(physical_address: int, size: int = 4) -> _Event:
    return ("read", _BAR0_BASE + physical_address, size)


def _write(physical_address: int, data: bytes) -> _Event:
    return ("write", _BAR0_BASE + physical_address, data)


def _alloc(size: int, align: int, result: int) -> _Event:
    return ("alloc", size, align, result)


def _free(address: int) -> _Event:
    return ("free", address)


def _map(
    virtual_address: int,
    physical_address: int,
    level: VmLevel = VmLevel.PTB,
    *,
    uncached: bool = True,
    fragment: int = 0,
) -> _Event:
    return ("map", virtual_address, physical_address, level, uncached, fragment)


def _unmap(virtual_address: int) -> list[_Event]:
    return [("unmap", virtual_address), ("flush", "gc"), ("flush", "mm")]


_FLUSH: list[_Event] = [("flush", "gc"), ("flush", "mm")]


class _RecordingAllocator(TLSFAllocator):
    def __init__(self, trace: list[_Event], size: int, base: int) -> None:
        super().__init__(size, base=base, block_size=PAGE_TABLE_SIZE)
        self.trace = trace
        self.suppressed = 0

    # Recording seams deliberately extend the production method without changing it.
    # ty: ignore[missing-override-decorator]
    def alloc(self, req_size: int, align: int = 1) -> int:
        result = super().alloc(req_size, align)
        if not self.suppressed:
            self.trace.append(_alloc(req_size, align, result))
        return result

    # Recording seams deliberately extend the production method without changing it.
    # ty: ignore[missing-override-decorator]
    def free(self, start: int) -> None:
        if not self.suppressed:
            self.trace.append(_free(start))
        super().free(start)


class _RecordingManager(PageTableManager):
    map_page_calls: int = 0
    map_pages_calls: list[int]

    def __init__(
        self,
        memory: amd_queue_module.PageTableMemory,
        allocator: TLSFAllocator,
        *,
        flush: "Callable[[], None]",
        root_physical_address: int | None = None,
    ) -> None:
        super().__init__(
            memory,
            allocator,
            flush=flush,
            root_physical_address=root_physical_address,
        )
        self.map_page_calls = 0
        self.map_pages_calls = []

    def _recorder(self) -> _RecordingAllocator:
        return cast("_RecordingAllocator", self._allocator)

    # Recording seams deliberately extend the production method without changing it.
    # ty: ignore[missing-override-decorator]
    def map_page(  # noqa: PLR0913 - mirrors the recorded hardware encoding controls
        self,
        virtual_address: int,
        physical_address: int,
        level: VmLevel,
        *,
        address_space: AddressSpace = AddressSpace.PHYS,
        uncached: bool = False,
        snooped: bool = False,
        fragment: int = 0,
    ) -> "MappingRecord":
        self.map_page_calls += 1
        recorder = self._recorder()
        recorder.trace.append(
            _map(virtual_address, physical_address, level, uncached=uncached, fragment=fragment)
        )
        recorder.suppressed += 1
        try:
            return super().map_page(
                virtual_address,
                physical_address,
                level,
                address_space=address_space,
                uncached=uncached,
                snooped=snooped,
                fragment=fragment,
            )
        finally:
            recorder.suppressed -= 1

    # Recording seams deliberately extend the production method without changing it.
    # ty: ignore[missing-override-decorator]
    def map_pages(  # noqa: PLR0913 - mirrors the recorded hardware encoding controls
        self,
        virtual_address: int,
        physical_address: int,
        page_count: int,
        level: VmLevel,
        *,
        address_space: AddressSpace = AddressSpace.PHYS,
        uncached: bool = False,
        snooped: bool = False,
        fragment: int = 0,
    ) -> "tuple[MappingRecord, ...]":
        self.map_pages_calls.append(page_count)
        recorder = self._recorder()
        step = leaf_size(level)
        recorder.trace.extend(
            _map(
                virtual_address + index * step,
                physical_address + index * step,
                level,
                uncached=uncached,
                fragment=fragment,
            )
            for index in range(page_count)
        )
        recorder.suppressed += 1
        try:
            return super().map_pages(
                virtual_address,
                physical_address,
                page_count,
                level,
                address_space=address_space,
                uncached=uncached,
                snooped=snooped,
                fragment=fragment,
            )
        finally:
            recorder.suppressed -= 1

    # Recording seams deliberately extend the production method without changing it.
    # ty: ignore[missing-override-decorator]
    def unmap(self, virtual_address: int) -> "MappingRecord":
        recorder = self._recorder()
        recorder.trace.append(("unmap", virtual_address))
        recorder.suppressed += 1
        try:
            return super().unmap(virtual_address)
        finally:
            recorder.suppressed -= 1

    # Recording seams deliberately extend the production method without changing it.
    # ty: ignore[missing-override-decorator]
    def unmap_many(self, virtual_addresses: "Iterable[int]") -> "tuple[MappingRecord, ...]":
        addresses = tuple(virtual_addresses)
        recorder = self._recorder()
        recorder.trace.extend(("unmap", virtual_address) for virtual_address in addresses)
        recorder.suppressed += 1
        try:
            return super().unmap_many(addresses)
        finally:
            recorder.suppressed -= 1


@pytest.fixture(autouse=True)
def _record_queue_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = itertools.count()
    for module in (
        amd_queue_module,
        amd_vector_module,
        amd_wmma_module,
        amd_persistent_vector_module,
    ):
        monkeypatch.setattr(module, "PageTableManager", _RecordingManager, raising=False)
        monkeypatch.setattr(module, "monotonic", lambda: float(next(clock)), raising=False)


class _TraceSession(StubPciTransport):
    def __init__(self, trace: list[_Event], *, hdp_target: int = _HDP_TARGET) -> None:
        self._bytes: dict[int, int] = {}
        self.trace = trace
        self.on_doorbell: Callable[[_TraceSession, int], None] = lambda _session, _wptr: None
        self.store(_HDP_REMAP, _u32(hdp_target))

    def store(self, address: int, data: bytes) -> None:
        for offset, value in enumerate(data):
            self._bytes[address + offset] = value

    @override
    def pcie_mem_read(self, address: int, size: int) -> bytes:
        self.trace.append(("read", address, size))
        return bytes(self._bytes.get(address + offset, 0) for offset in range(size))

    @override
    def pcie_mem_write(self, address: int, data: "ReadableBuffer") -> None:
        raw = self._to_bytes(data)
        self.trace.append(("write", address, raw))
        self.store(address, raw)
        if address == _DOORBELL:
            self.on_doorbell(self, int.from_bytes(raw, "little"))
        if address == _DEQUEUE:
            self.store(_ACTIVE, _u32(0))


ControllerT = TypeVar("ControllerT", bound=AmdQueueController)


@dataclass(slots=True)
class _Harness(Generic[ControllerT]):
    controller: ControllerT
    session: _TraceSession
    trace: list[_Event]


def _harness(
    controller_type: type[ControllerT], *, hdp_target: int = _HDP_TARGET
) -> _Harness[ControllerT]:
    trace: list[_Event] = []
    memory = FakePageTableMemory()
    carve_out = plan_amd_scratch_carve_out(
        memory, _ROOT, vram_size=_VRAM_SIZE, bar0_size=_VRAM_SIZE
    )
    selected = carve_out.selected_free_range
    allocator = _RecordingAllocator(trace, selected.size, selected.physical_address)
    session = _TraceSession(trace, hdp_target=hdp_target)
    bars = (
        PciBarInfo(0, _BAR0_BASE, _VRAM_SIZE, prefetch=True, is_64bit=True),
        PciBarInfo(2, _BAR2_BASE, PAGE_TABLE_SIZE, prefetch=False, is_64bit=False),
        PciBarInfo(5, _BAR5_BASE, 64 << 20, prefetch=False, is_64bit=False),
    )
    vram, doorbell, mmio = (MmioRegion(bar=bar, session=session) for bar in bars)
    controller = controller_type(
        memory,
        carve_out,
        root_physical_address=_ROOT,
        gc=IpInstance(0, GC_HW_ID, 0, IpVersion(12, 0, 0), (_GC_BASE0, _GC_BASE1)),
        nbif=IpInstance(0, NBIF_HW_ID, 0, IpVersion(6, 3, 1), (0, 0, _NBIF_BASE2)),
        vram=vram,
        doorbell=doorbell,
        mmio=mmio,
        gc_flush=lambda: trace.append(("flush", "gc")),
        mm_flush=lambda: trace.append(("flush", "mm")),
        allocator=allocator,
    )
    return _Harness(controller, session, trace)


def _complete_with(
    physical_address: int, values: "Iterator[int]"
) -> "Callable[[_TraceSession, int], None]":
    def complete(session: _TraceSession, _wptr: int) -> None:
        session.store(_BAR0_BASE + physical_address, _u32(next(values)))

    return complete


def _kernel(**changes: object) -> AmdKernelImage:
    kernel = AmdKernelImage(
        image=_IMAGE,
        descriptor_offset=0x80,
        entry_point=_ENTRY_POINT,
        rsrc1=0x00110022,
        rsrc2=0x00330084,
        rsrc3=0x00550066,
        wave32=True,
        private_segment_size=0,
        group_segment_size=0,
        kernarg_segment_size=_KERNARG_SIZE,
        enable_dispatch_ptr=0,
        enable_private_segment_sgpr=0,
    )
    return replace(kernel, **changes)


def _activation(*, stop_at_hdp_flush: bool = False, layout: _Layout = _SINGLE_USE) -> list[_Event]:
    plan = plan_mqd(layout.addresses, ring_size=layout.ring_size, eop_size=AMD_QUEUE_EOP_SIZE)
    events: list[_Event] = []
    for operation in plan.operations:
        if isinstance(operation, HdpFlush):
            events.append(("read", _HDP_REMAP, 4))
            if stop_at_hdp_flush:
                return events
            events.append(("write", _BAR5_BASE + _HDP_TARGET, _u32(0)))
        else:
            assert isinstance(operation, RegisterWrite)
            base = _GC_BASE1 if operation.base_index else _GC_BASE0
            events.append(
                ("write", _BAR5_BASE + (base + operation.offset) * 4, _u32(operation.value))
            )
    return events


def _queue_open(
    extra_mappings: list[_Event], uploads: list[_Event], *, layout: _Layout = _SINGLE_USE
) -> list[_Event]:
    plan = plan_mqd(layout.addresses, ring_size=layout.ring_size, eop_size=AMD_QUEUE_EOP_SIZE)
    return [
        *(_map(page, _RING + page - _V) for page in layout.ring_pages),
        _map(layout.pointer_v, layout.pointer),
        _map(layout.eop_v, layout.eop),
        _map(layout.completion_v, layout.completion),
        *extra_mappings,
        *_FLUSH,
        _write(layout.pointer, bytes(16)),
        _write(layout.completion, _u32(0)),
        *uploads,
        _write(_MQD, plan.mqd),
        *_activation(layout=layout),
    ]


def _queue_allocations(layout: _Layout = _SINGLE_USE) -> list[_Event]:
    return [
        _alloc(_P, _P, _MQD),
        _alloc(layout.ring_size, _P, _RING),
        *(_alloc(_P, _P, address) for address in (layout.pointer, layout.eop, layout.completion)),
    ]


def _submission(
    commands: tuple[int, ...], wptr: int = 0, *, layout: _Layout = _SINGLE_USE
) -> list[_Event]:
    submission = write_ring(commands, ring_dwords=layout.ring_dwords, wptr=wptr)
    events: list[_Event] = [
        _write(
            _RING + ring_write.offset * 4,
            struct.pack(f"<{len(ring_write.words)}I", *ring_write.words),
        )
        for ring_write in submission.ring_writes
    ]
    events.extend(
        (
            _write(layout.pointer + 8, _u64(submission.wptr)),
            ("write", _DOORBELL, _u64(submission.doorbell_value)),
        )
    )
    return events


def _deactivation() -> list[_Event]:
    return [
        ("write", _GRBM, _u32(_ME1_SELECTION)),
        ("read", _ACTIVE, 4),
        ("write", _DEQUEUE, _u32(2)),
        ("write", _SPI_RESET, _u32(1)),
        ("read", _ACTIVE, 4),
        ("write", _GRBM, _u32(0)),
    ]


def _release(mapped: list[int], allocations: list[int]) -> list[_Event]:
    events: list[_Event] = []
    for virtual_address in reversed(mapped):
        events.extend(_unmap(virtual_address))
    events.extend(_free(address) for address in reversed(allocations))
    return events


_QUEUE_MAPPED = [_RING_V, _POINTER_V, _EOP_V, _COMPLETION_V]
_QUEUE_ALLOCATED = [_MQD, _RING, _POINTER, _EOP, _COMPLETION]


def test_layout_helper_matches_pinned_single_use_and_persistent_addresses() -> None:
    assert _SINGLE_USE.addresses == _ADDRESSES
    assert _SINGLE_USE.mapped == _QUEUE_MAPPED
    assert _SINGLE_USE.allocated == _QUEUE_ALLOCATED
    assert _SINGLE_USE.completion_v == _COMPLETION_V
    assert _SINGLE_USE.ring_dwords == _RING_DWORD_COUNT
    assert _PERSISTENT.ring_size == AMD_PERSISTENT_VECTOR_RING_SIZE
    ring_pages = AMD_PERSISTENT_VECTOR_RING_SIZE // _P
    assert _PERSISTENT.ring_pages == [_V + index * _P for index in range(ring_pages)]
    assert _PERSISTENT.pointer == _S + _P + AMD_PERSISTENT_VECTOR_RING_SIZE
    assert _PERSISTENT.completion_v == _V + AMD_PERSISTENT_VECTOR_RING_SIZE + 2 * _P
    assert _PERSISTENT_IMAGE_V == _V + AMD_PERSISTENT_VECTOR_RING_SIZE + 3 * _P


def test_golden_nop_queue_lifecycle() -> None:
    harness = _harness(AmdQueueController)
    harness.session.on_doorbell = _complete_with(_COMPLETION, itertools.repeat(_COMPLETION_VALUE))
    commands = encode_nop(completion_address=_COMPLETION_V, completion_value=_COMPLETION_VALUE)

    harness.controller.run(timeout=0.5, completion_value=_COMPLETION_VALUE)

    assert harness.trace == [
        *_queue_allocations(),
        *_queue_open([], []),
        *_submission(commands),
        _read(_COMPLETION),
        *_deactivation(),
        *_release(_QUEUE_MAPPED, _QUEUE_ALLOCATED),
    ]


def _vector_spec(
    program_base: int,
    kernarg_address: int,
    global_threads: int,
    completion_value: int,
    *,
    completion_address: int = _COMPLETION_V,
) -> DispatchSpec:
    return DispatchSpec(
        program_base=program_base,
        entry_point=_ENTRY_POINT,
        kernarg_address=kernarg_address,
        completion_address=completion_address,
        rsrc1=0x00110022,
        rsrc2=0x00330084,
        rsrc3=0x00550066,
        global_size=(global_threads, 1, 1),
        local_size=(64, 1, 1),
        wave32=True,
        completion_value=completion_value,
    )


_VECTOR_A = struct.pack("<256f", *(float(i) for i in range(256)))
_VECTOR_B = struct.pack("<256f", *(float(255 - i) for i in range(256)))


def _vector_add_events(*, complete: bool) -> list[_Event]:
    image, a, b, output, kernarg = (_S + index * _P for index in range(5, 10))
    image_v, a_v, b_v, output_v, kernarg_v = (_V + index * _P for index in range(4, 9))
    kernargs = struct.pack("<QQQI", a_v, b_v, output_v, 256).ljust(0x2C, b"\0")
    kernargs = (kernargs + struct.pack("<III", 64, 1, 1)).ljust(_KERNARG_SIZE, b"\0")
    spec = _vector_spec(image_v, kernarg_v, 256, _COMPLETION_VALUE)
    events = [
        *_queue_allocations(),
        _alloc(_P, _P, image),
        *(_alloc(_P, _P, address) for address in (a, b, output, kernarg)),
        *_queue_open(
            [
                _map(image_v, image),
                _map(a_v, a),
                _map(b_v, b),
                _map(output_v, output),
                _map(kernarg_v, kernarg),
            ],
            [
                _write(image, _IMAGE),
                _write(a, _VECTOR_A),
                _write(b, _VECTOR_B),
                _write(output, bytes(1024)),
                _write(kernarg, kernargs),
            ],
        ),
        *_submission(encode_dispatch(spec)),
        _read(_COMPLETION),
    ]
    if complete:
        events.append(_read(output, 1024))
    return [
        *events,
        *_deactivation(),
        *_release(
            [*_QUEUE_MAPPED, image_v, a_v, b_v, output_v, kernarg_v],
            [*_QUEUE_ALLOCATED, image, a, b, output, kernarg],
        ),
    ]


def test_golden_vector_add_lifecycle() -> None:
    harness = _harness(AmdVectorController)
    harness.session.on_doorbell = _complete_with(_COMPLETION, itertools.repeat(_COMPLETION_VALUE))

    harness.controller.execute(
        _kernel(), _VECTOR_A, _VECTOR_B, timeout=0.5, completion_value=_COMPLETION_VALUE
    )

    assert harness.trace == _vector_add_events(complete=True)


def test_golden_dispatch_timeout_still_deactivates_and_releases() -> None:
    harness = _harness(AmdVectorController)

    with pytest.raises(AmdQueueTimeoutError, match="dispatch completion"):
        harness.controller.execute(
            _kernel(), _VECTOR_A, _VECTOR_B, timeout=0.5, completion_value=_COMPLETION_VALUE
        )

    assert harness.trace == _vector_add_events(complete=False)


_ELEMENTWISE_A = _V - 3 * _P
_ELEMENTWISE_B = _V - 2 * _P
_ELEMENTWISE_OUT = _V - _P


def _elementwise_kernargs(element_count: int, alpha: float = 1.0) -> bytes:
    return struct.pack(
        "<QQQIfQQ", _ELEMENTWISE_A, _ELEMENTWISE_B, _ELEMENTWISE_OUT, element_count, alpha, 0, 0
    ).ljust(_KERNARG_SIZE, b"\0")


def test_golden_single_use_elementwise_lifecycle() -> None:
    harness = _harness(AmdVectorController)
    harness.session.on_doorbell = _complete_with(_COMPLETION, itertools.repeat(_COMPLETION_VALUE))
    image, kernarg = _S + 5 * _P, _S + 6 * _P
    image_v, kernarg_v = _V + 4 * _P, _V + 5 * _P
    spec = _vector_spec(image_v, kernarg_v, 128, _COMPLETION_VALUE)

    harness.controller.execute_elementwise(
        _kernel(),
        AmdElementwiseOperation.ADD,
        _ELEMENTWISE_A,
        _ELEMENTWISE_B,
        _ELEMENTWISE_OUT,
        65,
        alpha=1.5,
        timeout=0.5,
        completion_value=_COMPLETION_VALUE,
    )

    assert harness.trace == [
        *_queue_allocations(),
        _alloc(_P, _P, image),
        _alloc(_P, _P, kernarg),
        *_queue_open(
            [_map(image_v, image), _map(kernarg_v, kernarg)],
            [_write(image, _IMAGE), _write(kernarg, _elementwise_kernargs(65, 1.5))],
        ),
        *_submission(encode_dispatch(spec)),
        _read(_COMPLETION),
        *_deactivation(),
        *_release([*_QUEUE_MAPPED, image_v, kernarg_v], [*_QUEUE_ALLOCATED, image, kernarg]),
    ]


def test_golden_wmma_lifecycle() -> None:
    harness = _harness(AmdWmmaController)
    dispatch_count = 3
    matrix_bytes = _WMMA_N * _WMMA_N * 2
    image = (_S + 5 * _P + _LARGE_PAGE_SIZE - 1) & -_LARGE_PAGE_SIZE
    a, bt, c = (image + index * _LARGE_PAGE_SIZE for index in range(1, 4))
    kernarg, timing = _S + 5 * _P, _S + 6 * _P
    image_v = (_COMPLETION_V + _P + _LARGE_PAGE_SIZE - 1) & -_LARGE_PAGE_SIZE
    a_v, bt_v, c_v = (image_v + index * _LARGE_PAGE_SIZE for index in range(1, 4))
    kernarg_v = c_v + _LARGE_PAGE_SIZE
    timing_v = kernarg_v + _P
    input_a = bytes(range(256)) * (matrix_bytes // 256)
    input_bt = bytes(reversed(range(256))) * (matrix_bytes // 256)
    input_c = bytes(matrix_bytes)
    values = itertools.count(_COMPLETION_VALUE)

    def complete(session: _TraceSession, _wptr: int) -> None:
        index = next(values) - _COMPLETION_VALUE
        session.store(_BAR0_BASE + timing + index * 16, struct.pack("<QQ", 100, 200 + index))
        session.store(_BAR0_BASE + _COMPLETION, _u32(_COMPLETION_VALUE + index))

    harness.session.on_doorbell = complete
    kernel = _kernel(group_segment_size=_WMMA_LDS_BYTES)
    spec = DispatchSpec(
        program_base=image_v,
        entry_point=_ENTRY_POINT,
        kernarg_address=kernarg_v,
        completion_address=_COMPLETION_V,
        rsrc1=0x00110022,
        rsrc2=0x00330084,
        rsrc3=0x00550066,
        global_size=(_WMMA_N // 128 * 128, _WMMA_N // 128, 1),
        local_size=(128, 1, 1),
        wave32=True,
        completion_value=_COMPLETION_VALUE,
    )
    dispatches: list[_Event] = []
    wptr = 0
    for index in range(dispatch_count):
        commands = encode_timed_dispatch(
            replace(spec, completion_value=_COMPLETION_VALUE + index),
            start_address=timing_v + index * 16,
            end_address=timing_v + index * 16 + 8,
        )
        dispatches.extend((*_submission(commands, wptr), _read(_COMPLETION)))
        wptr += len(commands)
    large = {"level": VmLevel.PDB0, "uncached": False, "fragment": _WMMA_FRAGMENT}

    harness.controller.execute(
        kernel,
        input_a,
        input_bt,
        input_c,
        n=_WMMA_N,
        timeout=0.5,
        completion_value=_COMPLETION_VALUE,
        warmups=1,
        iterations=2,
    )

    assert harness.trace == [
        *_queue_allocations(),
        _alloc(_LARGE_PAGE_SIZE, _LARGE_PAGE_SIZE, image),
        *(_alloc(_LARGE_PAGE_SIZE, _LARGE_PAGE_SIZE, address) for address in (a, bt, c)),
        _alloc(_P, _P, kernarg),
        _alloc(_P, _P, timing),
        *_queue_open(
            [
                _map(kernarg_v, kernarg),
                _map(timing_v, timing),
                _map(image_v, image, **large),
                _map(a_v, a, **large),
                _map(bt_v, bt, **large),
                _map(c_v, c, **large),
            ],
            [
                _write(image, _IMAGE),
                _write(a, input_a),
                _write(bt, input_bt),
                _write(c, input_c),
                _write(kernarg, struct.pack("<QQQ", c_v, a_v, bt_v).ljust(_KERNARG_SIZE, b"\0")),
                _write(timing, bytes(dispatch_count * 16)),
            ],
        ),
        *dispatches,
        _read(timing, dispatch_count * 16),
        _read(c, 64 * _WMMA_N * 2),
        *_deactivation(),
        *_release(
            [*_QUEUE_MAPPED, kernarg_v, timing_v, image_v, a_v, bt_v, c_v],
            [*_QUEUE_ALLOCATED, image, a, bt, c, kernarg, timing],
        ),
    ]


_PERSISTENT_IMAGE = _PERSISTENT.completion + _P
_PERSISTENT_KERNARG = _PERSISTENT_IMAGE + AMD_PERSISTENT_VECTOR_IMAGE_CAPACITY
_PERSISTENT_IMAGE_V = _PERSISTENT.end_v
_PERSISTENT_KERNARG_V = _PERSISTENT_IMAGE_V + AMD_PERSISTENT_VECTOR_IMAGE_CAPACITY
_PERSISTENT_IMAGE_PAGES = [
    _PERSISTENT_IMAGE_V + offset for offset in range(0, AMD_PERSISTENT_VECTOR_IMAGE_CAPACITY, _P)
]
_PERSISTENT_MAPPED = [*_PERSISTENT.mapped, *_PERSISTENT_IMAGE_PAGES, _PERSISTENT_KERNARG_V]
_PERSISTENT_ALLOCATED = [*_PERSISTENT.allocated, _PERSISTENT_IMAGE, _PERSISTENT_KERNARG]


def _persistent_release() -> list[_Event]:
    return [
        *(("unmap", virtual_address) for virtual_address in reversed(_PERSISTENT_MAPPED)),
        *_FLUSH,
        *(_free(address) for address in reversed(_PERSISTENT_ALLOCATED)),
    ]


def _persistent_start(*, stop_at_hdp_flush: bool = False) -> list[_Event]:
    events = [
        *_queue_allocations(_PERSISTENT),
        _alloc(AMD_PERSISTENT_VECTOR_IMAGE_CAPACITY, _P, _PERSISTENT_IMAGE),
        _alloc(_P, _P, _PERSISTENT_KERNARG),
        *_queue_open(
            [
                *(
                    _map(page, _PERSISTENT_IMAGE + page - _PERSISTENT_IMAGE_V)
                    for page in _PERSISTENT_IMAGE_PAGES
                ),
                _map(_PERSISTENT_KERNARG_V, _PERSISTENT_KERNARG),
            ],
            [],
            layout=_PERSISTENT,
        ),
    ]
    if stop_at_hdp_flush:
        activation = _activation(layout=_PERSISTENT)
        events[-len(activation) :] = _activation(stop_at_hdp_flush=True, layout=_PERSISTENT)
    return events


def _persistent_dispatch(  # noqa: PLR0913 - one expected dispatch trace
    kernel: AmdKernelImage,
    *,
    slot: int,
    completion_value: int,
    wptr: int,
    wait: bool = True,
    upload: bool = True,
) -> list[_Event]:
    spec = _vector_spec(
        _PERSISTENT_IMAGE_V + slot * AMD_PERSISTENT_VECTOR_IMAGE_SLOT_SIZE,
        _PERSISTENT_KERNARG_V,
        64,
        completion_value,
        completion_address=_PERSISTENT.completion_v,
    )
    image = _PERSISTENT_IMAGE + slot * AMD_PERSISTENT_VECTOR_IMAGE_SLOT_SIZE
    events: list[_Event] = [
        *([_write(image, kernel.image)] if upload else []),
        _write(_PERSISTENT_KERNARG, _elementwise_kernargs(64)),
        ("flush", "gc"),
        *_submission(encode_dispatch(spec), wptr, layout=_PERSISTENT),
    ]
    if wait:
        events.append(_read(_PERSISTENT.completion))
    return events


def _persistent_execute(
    harness: _Harness[AmdPersistentVectorController], kernel: AmdKernelImage
) -> None:
    harness.controller.execute_elementwise(
        kernel,
        AmdElementwiseOperation.ADD,
        _ELEMENTWISE_A,
        _ELEMENTWISE_B,
        _ELEMENTWISE_OUT,
        64,
        timeout=0.5,
    )


def test_golden_persistent_start_reuse_recycle_and_close() -> None:
    harness = _harness(AmdPersistentVectorController)
    harness.session.on_doorbell = _complete_with(_PERSISTENT.completion, itertools.count(1))
    kernels = [
        _kernel(image=bytes([index]) * len(_IMAGE))
        for index in range(AMD_PERSISTENT_VECTOR_IMAGE_SLOT_COUNT + 1)
    ]
    command_dwords = len(encode_dispatch(_vector_spec(_V, _V, 64, 1)))

    for kernel in (kernels[0], *kernels):
        _persistent_execute(harness, kernel)
    harness.controller.close()

    expected = [*_persistent_start()]
    expected += _persistent_dispatch(kernels[0], slot=0, completion_value=1, wptr=0)
    for index, kernel in enumerate(kernels[:-1]):
        expected += _persistent_dispatch(
            kernel,
            slot=index,
            completion_value=index + 2,
            wptr=(index + 1) * command_dwords,
            upload=index != 0,
        )
    expected += [
        *_deactivation(),
        *_persistent_release(),
        *_persistent_start(),
        *_persistent_dispatch(kernels[-1], slot=0, completion_value=len(kernels) + 1, wptr=0),
        *_deactivation(),
        *_persistent_release(),
    ]
    assert harness.trace == expected


def test_golden_persistent_activation_failure_quarantines_without_teardown() -> None:
    harness = _harness(AmdPersistentVectorController, hdp_target=0)

    with pytest.raises(AmdQueueStateError, match="HDP remap"):
        _persistent_execute(harness, _kernel())
    with pytest.raises(AmdQueueStateError, match="refusing unsafe teardown"):
        harness.controller.close()

    assert harness.trace == _persistent_start(stop_at_hdp_flush=True)
    assert harness.controller.quarantined


def test_golden_persistent_dispatch_timeout_quarantines_without_teardown() -> None:
    harness = _harness(AmdPersistentVectorController)

    with pytest.raises(AmdQueueTimeoutError, match="dispatch completion"):
        _persistent_execute(harness, _kernel())
    with pytest.raises(AmdQueueStateError, match="refusing unsafe teardown"):
        harness.controller.close()

    assert harness.trace == [
        *_persistent_start(),
        *_persistent_dispatch(_kernel(), slot=0, completion_value=1, wptr=0),
    ]
    assert harness.controller.quarantined


def test_golden_single_use_activation_failure_deactivates_and_releases() -> None:
    harness = _harness(AmdQueueController, hdp_target=0)

    with pytest.raises(AmdQueueStateError, match="HDP remap"):
        harness.controller.run(timeout=0.5, completion_value=_COMPLETION_VALUE)

    open_events = _queue_open([], [])
    open_events[-len(_activation()) :] = _activation(stop_at_hdp_flush=True)
    assert harness.trace == [
        *_queue_allocations(),
        *open_events,
        *_deactivation(),
        *_release(_QUEUE_MAPPED, _QUEUE_ALLOCATED),
    ]


def test_persistent_queue_open_coalesces_contiguous_pages_into_batched_map_pages() -> None:
    harness = _harness(AmdPersistentVectorController)
    harness.session.on_doorbell = _complete_with(_PERSISTENT.completion, itertools.count(1))

    _persistent_execute(harness, _kernel())
    owned = harness.controller._owned
    assert owned is not None
    manager = cast("_RecordingManager", owned.manager)
    assert manager.map_page_calls == 0
    assert manager.map_pages_calls == [len(_PERSISTENT_MAPPED)]

    harness.controller.close()
