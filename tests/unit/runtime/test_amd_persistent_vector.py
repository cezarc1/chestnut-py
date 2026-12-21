import struct
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import pytest
from typing_extensions import override

import chestnut_runtime.amd_persistent_vector as persistent_module
import chestnut_runtime.amd_queue as amd_queue_module
from chestnut_runtime import (
    AMD_QUEUE_VIRTUAL_ADDRESS,
    GC_HW_ID,
    NBIF_HW_ID,
    SCRATCH_PHYSICAL_BASE,
    AmdCustomLaunchSpec,
    AmdElementwiseDType,
    AmdElementwiseOperation,
    AmdElementwiseResult,
    AmdKernelImage,
    AmdMatmulSpec,
    AmdQueueStateError,
    AmdQueueTimeoutError,
    AmdRandomSpec,
    BlockState,
    FakePageTableMemory,
    IpInstance,
    IpVersion,
    MmioRegion,
    PciBarInfo,
    TLSFAllocator,
    encode_dispatch,
    plan_amd_scratch_carve_out,
)
from chestnut_runtime.amd_compiler import KernelCodeProperties
from chestnut_runtime.amd_custom import AMD_CUSTOM_MAX_IMAGE_BYTES
from chestnut_runtime.amd_gemv import GEMV_LDS_BYTES, AmdGemvSpec, gemv_kernargs, gemv_launch
from chestnut_runtime.amd_hdp import encode_hdp_flush_barrier
from chestnut_runtime.amd_matmul import (
    WMMA_MATMUL_LDS_BYTES,
    AmdMatmulOperand,
    AmdWmmaMatmulSpec,
    wmma_matmul_kernargs,
    wmma_matmul_launch,
)
from chestnut_runtime.amd_page_tables import PAGE_TABLE_ENTRIES, PAGE_TABLE_SIZE
from chestnut_runtime.amd_persistent_vector import (
    AMD_PERSISTENT_VECTOR_IMAGE_CAPACITY,
    AMD_PERSISTENT_VECTOR_IMAGE_SLOT_COUNT,
    AMD_PERSISTENT_VECTOR_IMAGE_SLOT_SIZE,
    AmdPersistentVectorController,
)
from chestnut_runtime.amd_pm4 import (
    encode_cs_partial_flush,
    encode_full_acquire_mem,
    write_ring,
)
from chestnut_runtime.amd_rows_matmul import (
    ROWS_MATMUL_LDS_BYTES,
    AmdRowsMatmulSpec,
    rows_matmul_kernargs,
    rows_matmul_launch,
)
from chestnut_runtime.amd_stream import AMD_STREAM_KERNARG_SLOT_SIZE, CommandArena
from chestnut_runtime.completion_backoff import CompletionBackoff
from chestnut_runtime.stream_graph import StreamGraph
from chestnut_runtime.stream_options import StreamOptions
from chestnut_runtime.stream_stats import SyncReason
from chestnut_runtime.stream_trace import launch_label
from tests.unit.runtime import StubPciTransport

if TYPE_CHECKING:
    from collections.abc import Callable

_BAR0_BASE = 0x1_0000_0000
_BAR2_BASE = 0x2_0000_0000
_BAR5_BASE = 0x3_0000_0000
_VRAM_SIZE = 128 << 20
_GC_BASE0 = 0x0003_0000
_GC_BASE1 = 0x0004_0000
_NBIF_BASE2 = 0x0008_0000
_HDP_TARGET = 0x0009_0000
_ROOT = 0x1000
_ACTIVE_OFFSET = 0x1FAB
_DEQUEUE_OFFSET = 0x1FC1
_HDP_REMAP_OFFSET = 301
_DOORBELL_OFFSET = 24
_ENTRY_POINT = 0x100
_KERNARG_SIZE = 64
_IMAGE = bytes(range(256)) * 2
_SECOND_IMAGE = bytes(255 - value for value in range(256)) * 2
_THIRD_IMAGE = b"\xa5" * len(_IMAGE)
_U32_MAX = 0xFFFFFFFF
_U64_LIMIT = 1 << 64
_SECOND_COMPLETION_VALUE = 2
_EXPECTED_QUEUE_CLOSE_COUNT = 2
_RING_SIZE = AmdPersistentVectorController.ring_size
_RING_DWORD_COUNT = _RING_SIZE // 4
# Physical allocation order: MQD page, contiguous ring, pointer, EOP, completion, image, kernarg.
_RING_PHYSICAL = SCRATCH_PHYSICAL_BASE + PAGE_TABLE_SIZE
_COMPLETION_PHYSICAL = _RING_PHYSICAL + _RING_SIZE + 2 * PAGE_TABLE_SIZE
_IMAGE_PHYSICAL = _COMPLETION_PHYSICAL + PAGE_TABLE_SIZE
_KERNARG_PHYSICAL = _IMAGE_PHYSICAL + AMD_PERSISTENT_VECTOR_IMAGE_CAPACITY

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


class _FakeSession(StubPciTransport):
    def __init__(
        self,
        *,
        complete: bool = True,
        deactivate: bool = True,
        fail_activation: bool = False,
    ) -> None:
        self._bytes: dict[int, int] = {}
        self.events: list[_Event] = []
        self.complete = complete
        self.deactivate = deactivate
        self.fail_activation = fail_activation
        self.doorbell_wptrs: list[int] = []
        self.completion_address = _BAR0_BASE + _COMPLETION_PHYSICAL
        self.ring_address = _BAR0_BASE + _RING_PHYSICAL
        self.active_address = _BAR5_BASE + _offset(_GC_BASE0, _ACTIVE_OFFSET)
        self.dequeue_address = _BAR5_BASE + _offset(_GC_BASE0, _DEQUEUE_OFFSET)
        self.doorbell_address = _BAR2_BASE + _DOORBELL_OFFSET
        self.store(_BAR5_BASE + _offset(_NBIF_BASE2, _HDP_REMAP_OFFSET), _u32(_HDP_TARGET))

    def store(self, address: int, data: bytes) -> None:
        for offset, value in enumerate(data):
            self._bytes[address + offset] = value

    def load(self, address: int, size: int) -> bytes:
        return bytes(self._bytes.get(address + offset, 0) for offset in range(size))

    def _complete_dispatch(self, wptr: int) -> None:
        if not self.complete:
            return
        completion_word_offset = (wptr - 3) % _RING_DWORD_COUNT
        completion_value = int.from_bytes(
            self.load(self.ring_address + completion_word_offset * 4, 4),
            "little",
        )
        self.store(self.completion_address, _u32(completion_value))

    @override
    def pcie_mem_read(self, address: int, size: int) -> bytes:
        self.events.append(_read(address, size))
        return self.load(address, size)

    def ring_words(self, first_dword: int, count: int) -> tuple[int, ...]:
        data = self.load(self.ring_address + first_dword * 4, count * 4)
        return tuple(int.from_bytes(data[i : i + 4], "little") for i in range(0, len(data), 4))

    @override
    def pcie_mem_write(self, address: int, data: bytes | bytearray | memoryview) -> None:
        raw = self._to_bytes(data)
        self.events.append(_write(address, raw))
        if address == self.active_address and self.fail_activation:
            msg = "injected activation failure"
            raise RuntimeError(msg)
        self.store(address, raw)
        if address == self.doorbell_address:
            wptr = int.from_bytes(raw, "little")
            self.doorbell_wptrs.append(wptr)
            self._complete_dispatch(wptr)
        if address == self.dequeue_address and self.deactivate:
            self.store(self.active_address, _u32(0))


@dataclass(slots=True)
class _Harness:
    controller: AmdPersistentVectorController
    fake: _FakeSession
    memory: FakePageTableMemory
    allocator: TLSFAllocator
    flushes: list[str]


def _harness(  # noqa: PLR0913 - fake device behaviour and stream options
    *,
    complete: bool = True,
    deactivate: bool = True,
    fail_activation: bool = False,
    fail_flush: bool = False,
    options: StreamOptions | None = None,
    fake: _FakeSession | None = None,
) -> _Harness:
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
    if fake is None:
        fake = _FakeSession(
            complete=complete,
            deactivate=deactivate,
            fail_activation=fail_activation,
        )
    bars = (
        PciBarInfo(0, _BAR0_BASE, _VRAM_SIZE, prefetch=True, is_64bit=True),
        PciBarInfo(2, _BAR2_BASE, PAGE_TABLE_SIZE, prefetch=False, is_64bit=False),
        PciBarInfo(5, _BAR5_BASE, 64 << 20, prefetch=False, is_64bit=False),
    )
    vram, doorbell, mmio = (MmioRegion(bar=bar, session=fake) for bar in bars)
    flushes: list[str] = []

    def gc_flush() -> None:
        flushes.append("gc")
        if fail_flush:
            msg = "injected flush failure"
            raise RuntimeError(msg)

    controller = AmdPersistentVectorController(
        memory,
        carve_out,
        root_physical_address=_ROOT,
        gc=_ip(GC_HW_ID, IpVersion(12, 0, 0), (_GC_BASE0, _GC_BASE1)),
        nbif=_ip(NBIF_HW_ID, IpVersion(6, 3, 1), (0, 0, _NBIF_BASE2)),
        vram=vram,
        doorbell=doorbell,
        mmio=mmio,
        gc_flush=gc_flush,
        mm_flush=lambda: flushes.append("mm"),
        allocator=allocator,
        options=options,
    )
    return _Harness(controller, fake, memory, allocator, flushes)


def _root_snapshot(memory: FakePageTableMemory) -> tuple[int, ...]:
    return tuple(memory.read_entry(_ROOT, index) for index in range(PAGE_TABLE_ENTRIES))


def _assert_released(harness: _Harness) -> None:
    assert _root_snapshot(harness.memory) == (0,) * PAGE_TABLE_ENTRIES
    assert all(block.state is BlockState.FREE for block in harness.allocator.blocks)


def _assert_quarantined(harness: _Harness) -> None:
    assert any(_root_snapshot(harness.memory))
    assert any(block.state is BlockState.ALLOCATED for block in harness.allocator.blocks)


def _execute_add(
    harness: _Harness,
    kernel: AmdKernelImage | None = None,
    *,
    element_count: int = 64,
    wait: bool = True,
) -> AmdElementwiseResult:
    va = AMD_QUEUE_VIRTUAL_ADDRESS - 3 * PAGE_TABLE_SIZE
    return harness.controller.execute_elementwise(
        _kernel() if kernel is None else kernel,
        AmdElementwiseOperation.ADD,
        va,
        va + PAGE_TABLE_SIZE,
        va + 2 * PAGE_TABLE_SIZE,
        element_count,
        wait=wait,
    )


def test_image_area_holds_64_slots_of_128_kib() -> None:
    slot_count = 64
    assert slot_count == AMD_PERSISTENT_VECTOR_IMAGE_SLOT_COUNT
    assert AMD_PERSISTENT_VECTOR_IMAGE_SLOT_SIZE == 128 * 1024
    assert AMD_PERSISTENT_VECTOR_IMAGE_CAPACITY == 8 * 1024 * 1024

    harness = _harness()
    controller = harness.controller
    images = [_kernel(image=_IMAGE + bytes([index])) for index in range(slot_count + 1)]
    for slot, image in enumerate(images[:slot_count]):
        assert controller._select_image_offset(image) == slot * 128 * 1024
    assert harness.controller.counters.queue_recycles == 0
    assert controller._select_image_offset(images[0]) == 0
    assert harness.controller.counters.queue_recycles == 0

    assert controller._select_image_offset(images[slot_count]) == 0
    assert harness.controller.counters.queue_recycles == 1
    assert list(controller._image_slots.values()) == [0]


def test_repeated_mixed_dispatches_reuse_queue_and_pack_exact_arguments() -> None:
    harness = _harness()
    input_a_va = AMD_QUEUE_VIRTUAL_ADDRESS - 4 * PAGE_TABLE_SIZE
    input_b_va = input_a_va + PAGE_TABLE_SIZE
    output_va = input_b_va + PAGE_TABLE_SIZE
    matmul_spec = AmdMatmulSpec(2, 3, 2, 3, 1, 1, 2)
    random_spec = AmdRandomSpec(seed=0xFEDCBA9876543210, offset=37)

    first = harness.controller.execute_elementwise(
        _kernel(),
        AmdElementwiseOperation.ADD,
        input_a_va,
        input_b_va,
        output_va,
        65,
        alpha=1.25,
    )
    second = harness.controller.execute_elementwise(
        _kernel(image=_SECOND_IMAGE, rsrc3=0x00550077),
        AmdElementwiseOperation.MATMUL,
        input_a_va,
        input_b_va,
        output_va,
        matmul_spec.output_element_count,
        matmul_spec=matmul_spec,
    )
    third = harness.controller.execute_elementwise(
        _kernel(image=_THIRD_IMAGE),
        AmdElementwiseOperation.RANDOM_UNIFORM,
        output_va,
        None,
        output_va,
        3,
        random_spec=random_spec,
    )
    results = (first, second, third)

    assert [result.dispatch.completion_value for result in results] == [1, 2, 3]
    assert [result.operation for result in results] == [
        AmdElementwiseOperation.ADD,
        AmdElementwiseOperation.MATMUL,
        AmdElementwiseOperation.RANDOM_UNIFORM,
    ]
    expected_wptr = 0
    for result in results:
        expected_wptr += len(encode_dispatch(result.dispatch))
        assert result.wptr == expected_wptr
        assert result.remaining_table_physical_addresses == (
            first.remaining_table_physical_addresses
        )
    assert _ROOT in first.remaining_table_physical_addresses
    assert harness.fake.doorbell_wptrs == [result.wptr for result in results]

    expected_kernargs = [
        struct.pack("<QQQIfQQ", input_a_va, input_b_va, output_va, 65, 1.25, 0, 0).ljust(
            _KERNARG_SIZE, b"\0"
        ),
        struct.pack(
            "<QQQIfQQ",
            input_a_va,
            input_b_va,
            output_va,
            matmul_spec.output_element_count,
            1.0,
            0,
            0,
        ).ljust(_KERNARG_SIZE, b"\0"),
        struct.pack(
            "<QQQIfQQ",
            output_va,
            output_va,
            output_va,
            3,
            1.0,
            random_spec.seed,
            random_spec.offset,
        ).ljust(_KERNARG_SIZE, b"\0"),
    ]
    kernarg_writes = [
        data
        for kind, address, data in harness.fake.events
        if kind == "write" and address == _BAR0_BASE + _KERNARG_PHYSICAL
    ]
    assert kernarg_writes == expected_kernargs
    assert all(kernargs[48:] == bytes(_KERNARG_SIZE - 48) for kernargs in expected_kernargs)
    image_addresses = [
        _BAR0_BASE + _IMAGE_PHYSICAL + index * AMD_PERSISTENT_VECTOR_IMAGE_SLOT_SIZE
        for index in range(3)
    ]
    image_writes = [
        (address, data)
        for kind, address, data in harness.fake.events
        if kind == "write" and address in image_addresses
    ]
    assert image_writes == list(
        zip(image_addresses, [_IMAGE, _SECOND_IMAGE, _THIRD_IMAGE], strict=True)
    )

    image_indices = [
        index
        for index, event in enumerate(harness.fake.events)
        if event[0] == "write" and event[1] in image_addresses
    ]
    doorbell_indices = [
        index
        for index, event in enumerate(harness.fake.events)
        if event[0] == "write" and event[1] == harness.fake.doorbell_address
    ]
    completion_indices = [
        index
        for index, event in enumerate(harness.fake.events)
        if event == _read(_BAR0_BASE + _COMPLETION_PHYSICAL)
    ]
    for index in range(len(results)):
        assert image_indices[index] < doorbell_indices[index] < completion_indices[index]
        if index:
            assert completion_indices[index - 1] < image_indices[index]

    assert harness.flushes == ["gc", "mm"] + ["gc"] * len(results)
    assert harness.fake.events.count(_write(_BAR5_BASE + _HDP_TARGET, _u32(0))) == 1
    dequeue_reset = _write(harness.fake.dequeue_address, _u32(2))
    assert dequeue_reset not in harness.fake.events
    _assert_quarantined(harness)
    owned = harness.controller._owned
    assert owned is not None
    queue_virtual_end = AMD_QUEUE_VIRTUAL_ADDRESS + _RING_SIZE + 3 * PAGE_TABLE_SIZE
    assert owned.mapped_virtual_addresses == [
        *range(AMD_QUEUE_VIRTUAL_ADDRESS, queue_virtual_end, PAGE_TABLE_SIZE),
        *range(
            queue_virtual_end,
            queue_virtual_end + AMD_PERSISTENT_VECTOR_IMAGE_CAPACITY,
            PAGE_TABLE_SIZE,
        ),
        queue_virtual_end + AMD_PERSISTENT_VECTOR_IMAGE_CAPACITY,
    ]
    assert len(owned.manager.mappings) == len(owned.mapped_virtual_addresses)

    harness.controller.close()
    assert _root_snapshot(harness.memory) == (0,) * PAGE_TABLE_ENTRIES
    assert all(block.state is BlockState.FREE for block in harness.allocator.blocks)
    assert harness.fake.events.count(dequeue_reset) == 1
    # Ring pages, then pointer/EOP/completion, image pages, and kernarg unmap in one batch.
    assert harness.flushes == ["gc", "mm"] + ["gc"] * len(results) + ["gc", "mm"]
    events_after_close = list(harness.fake.events)
    harness.controller.close()
    assert harness.fake.events == events_after_close


def test_ring_capacity_recycles_queue_before_wrap() -> None:
    harness = _harness()
    _execute_add(harness)
    starting_wptr = _RING_DWORD_COUNT - 5
    harness.controller._wptr = starting_wptr
    harness.fake.events.clear()

    result = _execute_add(harness, _kernel(image=_SECOND_IMAGE))

    commands = encode_dispatch(result.dispatch)
    expected = write_ring(commands, ring_dwords=_RING_DWORD_COUNT, wptr=0)
    expected_writes = [
        _write(
            _BAR0_BASE + _RING_PHYSICAL + ring_write.offset * 4,
            struct.pack(f"<{len(ring_write.words)}I", *ring_write.words),
        )
        for ring_write in expected.ring_writes
    ]
    actual_writes = [
        event
        for event in harness.fake.events
        if event[0] == "write"
        and _BAR0_BASE + _RING_PHYSICAL <= event[1] < _BAR0_BASE + _RING_PHYSICAL + _RING_SIZE
    ]
    assert len(expected.ring_writes) == 1
    assert actual_writes == expected_writes
    assert expected.ring_writes[0].words == commands
    assert expected.ring_writes[0].offset == 0
    assert result.wptr == len(commands)
    assert harness.fake.doorbell_wptrs[-1] == result.wptr
    assert result.dispatch.completion_value == _SECOND_COMPLETION_VALUE
    assert _u64(result.wptr) in [event[2] for event in harness.fake.events if event[0] == "write"]
    assert _write(_BAR0_BASE + _IMAGE_PHYSICAL, _SECOND_IMAGE) in harness.fake.events
    dequeue_reset = _write(harness.fake.dequeue_address, _u32(2))
    assert harness.fake.events.count(dequeue_reset) == 1
    harness.controller.close()
    assert harness.fake.events.count(dequeue_reset) == _EXPECTED_QUEUE_CLOSE_COUNT
    _assert_released(harness)


def test_completion_counter_maximum_and_wrap_are_explicit() -> None:
    harness = _harness()
    first = _execute_add(harness)
    harness.controller._next_completion_value = _U32_MAX
    maximum = _execute_add(harness, _kernel(image=_SECOND_IMAGE))
    assert maximum.dispatch.completion_value == _U32_MAX
    harness.fake.events.clear()

    with pytest.raises(AmdQueueStateError, match="completion counter would wrap"):
        _execute_add(harness)

    assert harness.fake.events == []
    assert harness.fake.doorbell_wptrs == [first.wptr, maximum.wptr]
    harness.controller.close()


def test_ring_counter_wrap_is_rejected_before_side_effects() -> None:
    harness = _harness()
    _execute_add(harness)
    harness.controller._wptr = _U64_LIMIT - 1
    harness.fake.events.clear()

    with pytest.raises(AmdQueueStateError, match="ring write pointer would wrap"):
        _execute_add(harness)

    assert harness.fake.events == []
    harness.controller.close()


def test_validation_and_image_growth_failures_have_no_side_effects() -> None:
    harness = _harness()
    oversized = _kernel(image=bytes(AMD_PERSISTENT_VECTOR_IMAGE_CAPACITY + 4))
    with pytest.raises(ValueError, match="element_count"):
        _execute_add(harness, element_count=0)
    with pytest.raises(AmdQueueStateError, match="exceeds slot capacity"):
        _execute_add(harness, oversized)
    assert harness.fake.events == []
    assert harness.flushes == []
    _assert_released(harness)

    _execute_add(harness)
    events_before = list(harness.fake.events)
    flushes_before = list(harness.flushes)
    with pytest.raises(AmdQueueStateError, match="exceeds slot capacity"):
        _execute_add(harness, oversized)
    with pytest.raises(ValueError, match="element_count"):
        _execute_add(harness, element_count=0)
    assert harness.fake.events == events_before
    assert harness.flushes == flushes_before

    result = _execute_add(harness, _kernel(image=_SECOND_IMAGE))
    assert result.dispatch.completion_value == _SECOND_COMPLETION_VALUE
    harness.controller.close()


def test_close_without_start_is_an_idempotent_noop() -> None:
    harness = _harness()

    harness.controller.close()
    harness.controller.close()

    assert harness.fake.events == []
    assert harness.flushes == []
    _assert_released(harness)
    with pytest.raises(AmdQueueStateError, match="closed"):
        _execute_add(harness)
    assert harness.fake.events == []


def test_completion_failure_quarantines_resources_and_blocks_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _harness(complete=False)
    times = iter((0.0, 1.0))
    monkeypatch.setattr(persistent_module, "monotonic", lambda: next(times))

    with pytest.raises(AmdQueueTimeoutError, match="dispatch completion"):
        _execute_add(harness)

    _assert_quarantined(harness)
    assert int.from_bytes(harness.fake.load(harness.fake.active_address, 4), "little") & 1
    events_before = list(harness.fake.events)
    flushes_before = list(harness.flushes)
    with pytest.raises(AmdQueueStateError, match=r"quarantined.*refusing unsafe teardown"):
        harness.controller.close()
    with pytest.raises(AmdQueueStateError, match="quarantined"):
        _execute_add(harness)
    assert harness.fake.events == events_before
    assert harness.flushes == flushes_before
    _assert_quarantined(harness)


def test_activation_failure_quarantines_partial_queue_resources() -> None:
    harness = _harness(fail_activation=True)

    with pytest.raises(RuntimeError, match="injected activation failure"):
        _execute_add(harness)

    _assert_quarantined(harness)
    events_before = list(harness.fake.events)
    with pytest.raises(AmdQueueStateError, match="refusing unsafe teardown"):
        harness.controller.close()
    assert harness.fake.events == events_before
    _assert_quarantined(harness)


def test_mapping_flush_failure_quarantines_owned_resources() -> None:
    harness = _harness(fail_flush=True)

    with pytest.raises(RuntimeError, match="injected flush failure"):
        _execute_add(harness)

    _assert_quarantined(harness)
    events_before = list(harness.fake.events)
    with pytest.raises(AmdQueueStateError, match="refusing unsafe teardown"):
        harness.controller.close()
    assert harness.fake.events == events_before
    _assert_quarantined(harness)


def test_deactivation_failure_preserves_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _harness(deactivate=False)
    _execute_add(harness)
    times = iter((0.0, 1.0))
    monkeypatch.setattr(amd_queue_module, "monotonic", lambda: next(times))

    with pytest.raises(AmdQueueTimeoutError, match="did not deactivate"):
        harness.controller.close(timeout=0.5)

    _assert_quarantined(harness)
    assert harness.flushes == ["gc", "mm", "gc"]
    events_before = list(harness.fake.events)
    with pytest.raises(AmdQueueStateError, match="refusing unsafe teardown"):
        harness.controller.close()
    assert harness.fake.events == events_before
    _assert_quarantined(harness)


def test_full_image_slots_recycle_queue_without_resource_growth() -> None:
    harness = _harness()
    results = [
        _execute_add(harness, _kernel(image=bytes([index]) * len(_IMAGE)))
        for index in range(AMD_PERSISTENT_VECTOR_IMAGE_SLOT_COUNT + 1)
    ]

    assert [
        result.dispatch.completion_value
        for result in results[:AMD_PERSISTENT_VECTOR_IMAGE_SLOT_COUNT]
    ] == list(range(1, AMD_PERSISTENT_VECTOR_IMAGE_SLOT_COUNT + 1))
    recycled = results[-1]
    assert recycled.dispatch.completion_value == AMD_PERSISTENT_VECTOR_IMAGE_SLOT_COUNT + 1
    assert recycled.wptr == len(encode_dispatch(recycled.dispatch))
    dequeue_reset = _write(harness.fake.dequeue_address, _u32(2))
    assert harness.fake.events.count(dequeue_reset) == 1
    assert len(harness.controller._image_slots) == 1

    harness.controller.close()
    assert harness.fake.events.count(dequeue_reset) == _EXPECTED_QUEUE_CLOSE_COUNT
    _assert_released(harness)


def test_async_completion_events_and_close_wait_for_real_tokens() -> None:
    harness = _harness(complete=False)
    assert harness.controller.record_event() == 0
    assert harness.controller.event_query(0)
    harness.controller.event_wait(0)

    first = _execute_add(harness, wait=False)
    assert first.dispatch.completion_value == 1
    assert harness.controller.record_event() == 1
    assert not harness.controller.event_query(1)
    assert not harness.controller.query()
    with pytest.raises(ValueError, match="event token"):
        harness.controller.event_query(2)

    harness.fake.store(harness.fake.completion_address, _u32(first.dispatch.completion_value))
    harness.controller.event_wait(1)
    assert harness.controller.event_query(1)
    second = _execute_add(harness, _kernel(image=_SECOND_IMAGE), wait=False)
    assert second.dispatch.completion_value == _SECOND_COMPLETION_VALUE
    assert not harness.controller.query()

    harness.fake.store(harness.fake.completion_address, _u32(second.dispatch.completion_value))
    harness.controller.close()
    assert harness.controller._pending_completion is None
    _assert_released(harness)


def test_issued_tokens_remain_valid_after_recycle() -> None:
    harness = _harness()
    first = _execute_add(harness)
    token = harness.controller.record_event()

    harness.controller._recycle()

    assert harness.controller._queue is None
    assert token == first.dispatch.completion_value
    assert harness.controller.event_query(token)
    harness.controller.close()
    _assert_released(harness)


def test_exactly_full_ring_recycles_instead_of_wrapping() -> None:
    harness = _harness()
    _execute_add(harness)
    harness.controller._wptr = _RING_DWORD_COUNT
    harness.fake.events.clear()

    result = _execute_add(harness, _kernel(image=_SECOND_IMAGE))

    commands = encode_dispatch(result.dispatch)
    assert result.wptr == len(commands)
    assert result.dispatch.completion_value == _SECOND_COMPLETION_VALUE
    assert _write(_BAR0_BASE + _IMAGE_PHYSICAL, _SECOND_IMAGE) in harness.fake.events
    dequeue_reset = _write(harness.fake.dequeue_address, _u32(2))
    assert harness.fake.events.count(dequeue_reset) == 1
    harness.controller.close()
    _assert_released(harness)


def test_dispatch_ending_exactly_at_ring_end_fits_without_recycle() -> None:
    harness = _harness()
    command_dwords = _execute_add(harness).wptr
    harness.controller._wptr = _RING_DWORD_COUNT - command_dwords
    harness.fake.events.clear()

    result = _execute_add(harness)

    assert result.wptr == _RING_DWORD_COUNT
    ring_writes = [
        event
        for event in harness.fake.events
        if event[0] == "write"
        and _BAR0_BASE + _RING_PHYSICAL <= event[1] < _BAR0_BASE + _RING_PHYSICAL + _RING_SIZE
    ]
    assert [event[1] for event in ring_writes] == [
        _BAR0_BASE + _RING_PHYSICAL + (_RING_DWORD_COUNT - command_dwords) * 4
    ]
    assert _write(harness.fake.dequeue_address, _u32(2)) not in harness.fake.events
    harness.controller.close()
    _assert_released(harness)


def test_launch_and_flush_counters() -> None:
    harness = _harness()
    _execute_add(harness)
    _execute_add(harness)

    counters = harness.controller.counters
    assert (counters.launches, counters.host_flushes, counters.image_uploads) == (2, 2, 1)
    assert counters.queue_recycles == 0
    harness.controller.close()


def test_in_stream_visibility_prepends_barrier_and_skips_host_flush() -> None:
    harness = _harness(options=StreamOptions(in_stream_visibility=True))
    first = _execute_add(harness)
    second = _execute_add(harness)

    barrier = encode_hdp_flush_barrier(harness.controller._nbif)
    command_dwords = len(barrier) + len(encode_dispatch(second.dispatch))
    ring = harness.fake.ring_words(second.wptr - command_dwords, command_dwords)
    assert ring == (*barrier, *encode_dispatch(second.dispatch))
    assert first.wptr == command_dwords
    counters = harness.controller.counters
    assert (counters.launches, counters.host_flushes) == (2, 1)
    harness.controller.close()


def test_mapping_change_forces_one_host_tlb_flush_before_next_submit() -> None:
    harness = _harness(options=StreamOptions(in_stream_visibility=True))
    _execute_add(harness)
    _execute_add(harness)
    harness.controller.mark_mappings_changed()
    _execute_add(harness)
    _execute_add(harness)

    counters = harness.controller.counters
    assert (counters.launches, counters.host_flushes, counters.tlb_flushes) == (4, 2, 2)
    harness.controller.close()


class _LaggingSession(_FakeSession):
    def __init__(self, *, advance_on_read: bool = True) -> None:
        super().__init__()
        self.submitted: list[int] = []
        self.completed = 0
        self.advance_on_read = advance_on_read

    @override
    def _complete_dispatch(self, wptr: int) -> None:
        offset = (wptr - 3) % _RING_DWORD_COUNT
        data = self.load(self.ring_address + offset * 4, 4)
        self.submitted.append(int.from_bytes(data, "little"))

    def finish_through(self, value: int) -> None:
        self.completed = value
        self.store(self.completion_address, _u32(value))

    @override
    def pcie_mem_read(self, address: int, size: int) -> bytes:
        if (
            address == self.completion_address
            and self.advance_on_read
            and self.completed < len(self.submitted)
        ):
            self.finish_through(self.submitted[self.completed])
        return super().pcie_mem_read(address, size)


_ASYNC = StreamOptions(async_submit=True, host_flush_requires_idle=False)
_SLOTS = 4
_ASYNC_DISPATCHES = 10


def test_async_submit_does_not_wait_between_dispatches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(persistent_module, "AMD_STREAM_KERNARG_SLOT_COUNT", _SLOTS)
    fake = _LaggingSession()
    harness = _harness(options=_ASYNC, fake=fake)

    for _ in range(_ASYNC_DISPATCHES):
        _execute_add(harness, wait=False)

    counters = harness.controller.counters
    assert counters.launches == _ASYNC_DISPATCHES
    assert counters.sync_waits == {SyncReason.KERNARG_REUSE: _ASYNC_DISPATCHES - _SLOTS}
    assert fake.submitted == list(range(1, _ASYNC_DISPATCHES + 1))
    assert fake.completed == _ASYNC_DISPATCHES - _SLOTS
    harness.controller.synchronize()
    assert fake.completed == _ASYNC_DISPATCHES
    harness.controller.close()


def test_async_dispatches_use_distinct_argument_slots(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(persistent_module, "AMD_STREAM_KERNARG_SLOT_COUNT", _SLOTS)
    harness = _harness(options=_ASYNC, fake=_LaggingSession())
    addresses = [
        _execute_add(harness, wait=False).dispatch.kernarg_address for _ in range(_SLOTS + 1)
    ]
    slot = AMD_STREAM_KERNARG_SLOT_SIZE
    assert addresses == [addresses[0] + index * slot for index in range(_SLOTS)] + [addresses[0]]
    harness.controller.synchronize()
    harness.controller.close()


def test_event_query_compares_timeline() -> None:
    fake = _LaggingSession(advance_on_read=False)
    harness = _harness(options=_ASYNC, fake=fake)
    tokens = []
    for _ in range(5):
        _execute_add(harness, wait=False)
        tokens.append(harness.controller.record_event())
    fake.finish_through(3)

    assert harness.controller.event_query(tokens[1])
    assert harness.controller.event_query(tokens[2])
    assert not harness.controller.event_query(tokens[3])
    assert not harness.controller.event_query(tokens[4])
    fake.finish_through(5)
    harness.controller.event_wait(tokens[4])
    harness.controller.close()


def test_waiting_dispatch_still_completes_with_async_submit() -> None:
    fake = _LaggingSession()
    harness = _harness(options=_ASYNC, fake=fake)
    _execute_add(harness, wait=False)
    result = _execute_add(harness, wait=True)
    assert fake.completed == result.dispatch.completion_value
    harness.controller.close()


def test_completion_counter_wrap_rejected_with_async_submit() -> None:
    harness = _harness(options=_ASYNC)
    _execute_add(harness, wait=False)
    harness.controller._next_completion_value = _U32_MAX + 1
    harness.fake.events.clear()

    with pytest.raises(AmdQueueStateError, match="completion counter would wrap"):
        _execute_add(harness, wait=False)

    assert not any(event[0] == "write" for event in harness.fake.events)
    harness.controller._next_completion_value = 3
    harness.controller.close()


def test_async_submit_rejects_arguments_larger_than_a_slot() -> None:
    harness = _harness(options=_ASYNC)
    big = _kernel(kernarg_segment_size=AMD_STREAM_KERNARG_SLOT_SIZE + 64)
    with pytest.raises(AmdQueueStateError, match="argument slot"):
        _execute_add(harness, big, wait=False)
    assert harness.fake.doorbell_wptrs == []
    harness.controller.close()


class _BatchSession(_LaggingSession):
    def __init__(self, *, lag: bool = False) -> None:
        super().__init__(advance_on_read=lag)
        self.lag = lag
        self.arena_virtual = 0
        self.arena_physical = 0

    @override
    def _complete_dispatch(self, wptr: int) -> None:
        offset = (wptr - 4) % _RING_DWORD_COUNT
        words = self.ring_words(offset, 4)
        address = words[1] | (words[2] << 32)
        dword_count = words[3] & 0xFFFFF
        physical = _BAR0_BASE + self.arena_physical + (address - self.arena_virtual)
        value = int.from_bytes(self.load(physical + (dword_count - 3) * 4, 4), "little")
        self.submitted.append(value)
        if not self.lag:
            self.finish_through(value)

    @override
    def pcie_mem_read(self, address: int, size: int) -> bytes:
        if address == self.completion_address and self.lag:
            later = [value for value in self.submitted if value > self.completed]
            if later:
                self.finish_through(later[0])
        return _FakeSession.pcie_mem_read(self, address, size)


_BATCH = 8


def _batched_harness(
    *, batch: int = _BATCH, lag: bool = False, in_stream: bool = True
) -> tuple[_Harness, _BatchSession]:
    fake = _BatchSession(lag=lag)
    options = StreamOptions(
        async_submit=True,
        async_free=True,
        batch_dispatches=batch,
        in_stream_visibility=in_stream,
    )
    harness = _harness(options=options, fake=fake)
    controller = harness.controller
    raw_kernarg = controller._kernargs.slot_count * controller._kernargs.slot_size
    kernarg_bytes = (raw_kernarg + PAGE_TABLE_SIZE - 1) & -PAGE_TABLE_SIZE
    fake.arena_virtual = controller._arena.base_virtual
    fake.arena_physical = _KERNARG_PHYSICAL + kernarg_bytes
    return harness, fake


def test_batch_accumulates_without_device_writes_until_flush() -> None:
    harness, fake = _batched_harness()
    for _ in range(_BATCH - 1):
        _execute_add(harness, wait=False)
    assert fake.doorbell_wptrs == []
    fake.events.clear()

    _execute_add(harness, wait=False)

    writes = [event for event in fake.events if event[0] == "write"]
    assert len(writes) == 5
    assert len(fake.doorbell_wptrs) == 1
    counters = harness.controller.counters
    assert (counters.launches, counters.batches) == (_BATCH, 1)
    assert fake.submitted == [_BATCH]
    harness.controller.close()


def test_ring_receives_only_indirect_buffer_packets() -> None:
    harness, fake = _batched_harness()
    for _ in range(2 * _BATCH):
        _execute_add(harness, wait=False)
    assert fake.doorbell_wptrs == [4, 8]
    first = fake.ring_words(0, 4)
    assert first[0] >> 8 & 0xFF == 0x3F
    assert (first[1] | first[2] << 32) == harness.controller._arena.base_virtual
    harness.controller.close()


@pytest.mark.parametrize("sync_point", ["synchronize", "query", "event_wait", "close"])
def test_every_sync_point_flushes_open_batch(sync_point: str) -> None:
    harness, fake = _batched_harness()
    for _ in range(3):
        _execute_add(harness, wait=False)
    token = harness.controller.record_event()
    assert fake.doorbell_wptrs == []

    controller = harness.controller
    if sync_point == "event_wait":
        controller.event_wait(token)
    else:
        getattr(controller, sync_point)()

    assert fake.submitted == [3]
    assert fake.completed == 3
    controller.close()


def test_kernarg_reuse_flushes_open_batch_before_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(persistent_module, "AMD_STREAM_KERNARG_SLOT_COUNT", _SLOTS)
    harness, fake = _batched_harness(lag=True)
    for _ in range(_SLOTS + 1):
        _execute_add(harness, wait=False)
    assert fake.submitted == [_SLOTS]
    assert harness.controller.counters.sync_waits == {SyncReason.KERNARG_REUSE: 1}
    harness.controller.close()


def test_arena_reuse_waits_for_batch_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    harness, fake = _batched_harness(batch=2, lag=True)
    monkeypatch.setattr(
        harness.controller,
        "_arena",
        CommandArena(harness.controller._arena.base_virtual, 0, size=1024),
    )
    for _ in range(8):
        _execute_add(harness, wait=False)
    assert SyncReason.ARENA_REUSE in harness.controller.counters.sync_waits
    harness.controller.synchronize()
    assert fake.completed == 8
    harness.controller.close()


def test_image_slot_recycle_sends_open_batch_first() -> None:
    harness, fake = _batched_harness(batch=5)
    for index in range(AMD_PERSISTENT_VECTOR_IMAGE_SLOT_COUNT + 1):
        _execute_add(harness, _kernel(image=bytes([index % 251 + 1]) * len(_IMAGE)), wait=False)
    assert harness.controller.counters.queue_recycles == 1
    assert fake.submitted[-1] == AMD_PERSISTENT_VECTOR_IMAGE_SLOT_COUNT
    assert fake.completed == AMD_PERSISTENT_VECTOR_IMAGE_SLOT_COUNT
    harness.controller.synchronize()
    harness.controller.close()


def test_async_dispatch_waits_for_the_previous_kernel() -> None:
    harness = _harness(options=StreamOptions(async_submit=True, in_stream_visibility=True))
    _execute_add(harness, wait=False)
    second = _execute_add(harness, wait=False)

    barrier = encode_hdp_flush_barrier(harness.controller._nbif)
    expected = (*barrier, *encode_cs_partial_flush(), *encode_dispatch(second.dispatch))
    assert harness.fake.ring_words(second.wptr - len(expected), len(expected)) == expected
    harness.controller.synchronize()
    harness.controller.close()


def test_every_batched_dispatch_waits_for_the_previous_kernel() -> None:
    harness, fake = _batched_harness(batch=3)
    results = [_execute_add(harness, wait=False) for _ in range(3)]

    words = fake.load(_BAR0_BASE + fake.arena_physical, 4096)
    stream = [int.from_bytes(words[i : i + 4], "little") for i in range(0, len(words), 4)]
    expected: list[int] = list(encode_hdp_flush_barrier(harness.controller._nbif))
    for result in results:
        expected += [*encode_cs_partial_flush(), *encode_dispatch(result.dispatch)]
    assert stream[: len(expected)] == expected
    harness.controller.close()


def test_validation_error_after_queued_dispatches_keeps_them() -> None:
    harness, fake = _batched_harness()
    for _ in range(3):
        _execute_add(harness, wait=False)

    with pytest.raises(ValueError, match="element_count"):
        _execute_add(harness, element_count=0, wait=False)

    assert not harness.controller.quarantined
    assert fake.doorbell_wptrs == []
    harness.controller.synchronize()
    assert fake.submitted == [3]
    assert fake.completed == 3
    _execute_add(harness, wait=True)
    harness.controller.close()


def test_trace_records_every_launch_and_resolves_gpu_times() -> None:
    harness = _harness(options=StreamOptions(trace=True))
    with launch_label("aten.add.Tensor"):
        first = _execute_add(harness)
    second = _execute_add(harness, element_count=32)
    trace = harness.controller.trace
    assert trace is not None
    records = trace.records()
    assert [r.label for r in records] == ["aten.add.Tensor", "ADD"]
    assert [r.timeline_value for r in records] == [
        first.dispatch.completion_value,
        second.dispatch.completion_value,
    ]
    assert records[1].sizes == (32,)
    harness.controller.close()


def test_trace_off_records_nothing_and_keeps_dispatch_words() -> None:
    harness = _harness()
    result = _execute_add(harness)
    assert harness.controller.trace is None
    words = harness.fake.ring_words(0, result.wptr)
    assert words == encode_dispatch(result.dispatch)
    harness.controller.close()


def test_fault_snapshot_names_the_pending_launch() -> None:
    fake = _LaggingSession(advance_on_read=False)
    harness = _harness(options=_ASYNC, fake=fake)
    for index in range(6):
        with launch_label(f"op{index + 1}"):
            _execute_add(harness, wait=False)
    fake.finish_through(5)

    with pytest.raises(AmdQueueTimeoutError):
        harness.controller.synchronize(timeout=0.01)

    snapshot = harness.controller.fault_snapshot()
    assert snapshot.last_completed_value == 5
    assert snapshot.pending_launch is not None
    assert (snapshot.pending_launch.timeline_value, snapshot.pending_launch.label) == (6, "op6")
    assert snapshot.ring_write_pointer == harness.controller._wptr


def test_idle_gated_host_flush_drains_queued_work_first() -> None:
    fake = _LaggingSession()
    harness = _harness(
        options=StreamOptions(async_submit=True, in_stream_visibility=True), fake=fake
    )
    observed: list[tuple[int, int]] = []
    original = harness.controller._gc_flush
    assert original is not None

    def gc_flush() -> None:
        observed.append((fake.completed, len(fake.submitted)))
        original()

    harness.controller._gc_flush = gc_flush
    for _ in range(3):
        _execute_add(harness, wait=False)
    harness.controller.mark_mappings_changed()
    _execute_add(harness, wait=False)

    assert observed[-1] == (3, 3)
    assert SyncReason.MAPPING_CHANGE in harness.controller.counters.sync_waits
    harness.controller.synchronize()
    harness.controller.close()


_GRAPH_VIRTUAL_BASE = 0x7100_0000_0000


def _graph_allocator(harness: _Harness) -> "Callable[[int], tuple[int, int]]":
    next_virtual = [_GRAPH_VIRTUAL_BASE]

    def allocate(nbytes: int) -> tuple[int, int]:
        mapped = (nbytes + PAGE_TABLE_SIZE - 1) & -PAGE_TABLE_SIZE
        physical = harness.allocator.alloc(mapped, align=PAGE_TABLE_SIZE)
        virtual = next_virtual[0]
        next_virtual[0] += mapped
        return virtual, physical

    return allocate


def _graph_harness(*, async_submit: bool = True, fake: _FakeSession | None = None) -> _Harness:
    options = StreamOptions(async_submit=async_submit, in_stream_visibility=True)
    harness = _harness(options=options, fake=fake)
    _execute_add(harness)
    return harness


def _captured_graph(harness: _Harness, launches: int = 3) -> StreamGraph:
    graph = StreamGraph(1)
    harness.controller.begin_capture(graph)
    for index in range(launches):
        kernel = _kernel() if index % 2 == 0 else _kernel(image=_SECOND_IMAGE)
        _execute_add(harness, kernel, wait=False)
    harness.controller.end_capture(graph, _graph_allocator(harness))
    return graph


def _count_subsequence(words: tuple[int, ...], needle: tuple[int, ...]) -> int:
    return sum(
        1
        for index in range(len(words) - len(needle) + 1)
        if words[index : index + len(needle)] == needle
    )


def test_capture_records_launches_without_device_traffic() -> None:
    harness = _graph_harness()
    controller = harness.controller
    launches_before = controller.counters.launches
    token_before = controller.record_event()
    graph = StreamGraph(1)
    controller.begin_capture(graph)
    harness.fake.events.clear()

    for _ in range(3):
        _execute_add(harness, wait=False)

    assert [event for event in harness.fake.events if event[0] == "write"] == []
    assert len(graph.launches) == 3
    assert controller.counters.launches == launches_before
    assert controller.record_event() == token_before
    controller.end_capture(graph, _graph_allocator(harness))
    controller.close()


def test_end_capture_uploads_images_arguments_and_commands_once() -> None:
    harness = _graph_harness()
    controller = harness.controller
    graph = StreamGraph(1)
    controller.begin_capture(graph)
    for index in range(3):
        _execute_add(
            harness, _kernel() if index % 2 == 0 else _kernel(image=_SECOND_IMAGE), wait=False
        )
    harness.fake.events.clear()

    controller.end_capture(graph, _graph_allocator(harness))

    writes = [event for event in harness.fake.events if event[0] == "write"]
    assert len(writes) == 3
    assert graph.image_bytes >= len(_IMAGE) + len(_SECOND_IMAGE)
    assert graph.command_dwords == len(graph.command_words)
    assert _count_subsequence(graph.command_words, encode_cs_partial_flush()) == 3
    assert controller.counters.graph_captures == 1
    controller.close()


def test_graph_commands_order_every_launch_without_async_submit() -> None:
    harness = _graph_harness(async_submit=False)
    graph = _captured_graph(harness, launches=4)
    assert _count_subsequence(graph.command_words, encode_cs_partial_flush()) == 4
    harness.controller.close()


def test_replay_writes_one_ring_entry_and_completes_on_the_timeline() -> None:
    harness = _graph_harness()
    controller = harness.controller
    graph = _captured_graph(harness)
    wptr = controller._wptr
    harness.fake.events.clear()

    controller.replay(graph)

    writes = [event for event in harness.fake.events if event[0] == "write"]
    assert len(writes) == 3
    entry = harness.fake.ring_words(wptr % _RING_DWORD_COUNT, controller._wptr - wptr)
    # Earlier eager work may still run: drain it before invalidating caches.
    flush = encode_cs_partial_flush()
    assert entry[: len(flush)] == flush
    assert entry[len(flush)] >> 8 & 0xFF == 0x58
    ib = next(index for index, word in enumerate(entry) if word >> 8 & 0xFF == 0x3F)
    assert (entry[ib + 1] | entry[ib + 2] << 32) == graph.command_virtual
    assert entry[ib + 3] & 0xFFFFF == graph.command_dwords
    token = controller.record_event()
    assert entry[-3] == token
    controller.synchronize()
    assert controller.event_query(token)
    counters = controller.counters
    assert (counters.graph_replays, counters.graph_launches) == (1, 3)
    controller.close()


def test_graph_survives_queue_recycle() -> None:
    harness = _graph_harness()
    controller = harness.controller
    graph = _captured_graph(harness)
    controller.replay(graph)
    controller._recycle()
    wptr = controller._wptr
    controller.replay(graph)
    entry = harness.fake.ring_words(wptr, controller._wptr - wptr)
    ib = next(index for index, word in enumerate(entry) if word >> 8 & 0xFF == 0x3F)
    assert (entry[ib + 1] | entry[ib + 2] << 32) == graph.command_virtual
    controller.synchronize()
    controller.close()


def test_nested_capture_and_replay_during_capture_raise() -> None:
    harness = _graph_harness()
    controller = harness.controller
    ready = _captured_graph(harness)
    graph = StreamGraph(2)
    controller.begin_capture(graph)
    with pytest.raises(AmdQueueStateError, match="already capturing"):
        controller.begin_capture(StreamGraph(3))
    with pytest.raises(AmdQueueStateError, match="while capturing"):
        controller.replay(ready)
    controller.end_capture(graph, _graph_allocator(harness))
    controller.close()


def test_empty_graph_replay_submits_nothing() -> None:
    harness = _graph_harness()
    controller = harness.controller
    graph = StreamGraph(1)
    controller.begin_capture(graph)
    controller.end_capture(graph, _graph_allocator(harness))
    harness.fake.events.clear()
    controller.replay(graph)
    assert harness.fake.events == []
    controller.close()


def test_capture_longer_than_one_indirect_buffer_fails_before_allocating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _graph_harness()
    controller = harness.controller
    graph = StreamGraph(1)
    controller.begin_capture(graph)
    for _ in range(3):
        _execute_add(harness, wait=False)
    monkeypatch.setattr(persistent_module, "_INDIRECT_BUFFER_MAX_DWORDS", 64)
    allocations: list[int] = []

    def allocate(nbytes: int) -> tuple[int, int]:
        allocations.append(nbytes)
        return _GRAPH_VIRTUAL_BASE, 0

    with pytest.raises(ValueError, match="indirect buffer"):
        controller.end_capture(graph, allocate)
    assert allocations == []
    controller.close()


def _submit_with_threads(
    harness: _Harness, local_threads: int, global_threads: int
) -> persistent_module.DispatchSpec:
    spec, _wptr, _queue = harness.controller._submit_kernel(
        _kernel(),
        b"\0" * 64,
        global_threads,
        wait=False,
        timeout=1.0,
        local_threads=local_threads,
    )
    return spec


def test_launch_carries_its_workgroup_size_through_batches_and_graphs() -> None:
    direct = _graph_harness(async_submit=False)
    assert _submit_with_threads(direct, 256, 512).local_size == (256, 1, 1)
    assert _submit_with_threads(direct, 64, 128).local_size == (64, 1, 1)
    direct.controller.close()

    harness, _fake = _batched_harness()
    assert _submit_with_threads(harness, 64, 128).local_size == (64, 1, 1)
    assert _submit_with_threads(harness, 256, 512).local_size == (256, 1, 1)
    harness.controller.close()

    harness = _graph_harness()
    controller = harness.controller
    graph = StreamGraph(1)
    controller.begin_capture(graph)
    assert _submit_with_threads(harness, 64, 128).local_size == (64, 1, 1)
    assert _submit_with_threads(harness, 256, 512).local_size == (256, 1, 1)
    assert [launch.local_threads for launch in graph.launches] == [64, 256]
    controller.end_capture(graph, _graph_allocator(harness))
    # COMPUTE_START_X..: zero offsets, then x/y/z threads per workgroup.
    assert _count_subsequence(graph.command_words, (0, 0, 0, 256, 1, 1, 0, 0)) == 1
    assert _count_subsequence(graph.command_words, (0, 0, 0, 64, 1, 1, 0, 0)) == 1
    controller.close()


def test_default_recorded_launch_uses_the_64_thread_workgroup() -> None:
    harness = _graph_harness()
    graph = StreamGraph(1)
    harness.controller.begin_capture(graph)
    _execute_add(harness, wait=False)
    assert [launch.local_threads for launch in graph.launches] == [64]
    harness.controller.end_capture(graph, _graph_allocator(harness))
    harness.controller.close()


@pytest.mark.parametrize(
    ("global_threads", "local_threads"), [(300, 256), (128, 96), (64, 512), (64, 16)]
)
def test_invalid_workgroup_size_is_rejected_before_any_side_effect(
    global_threads: int, local_threads: int
) -> None:
    harness = _graph_harness()
    launches = harness.controller.counters.launches
    with pytest.raises(ValueError, match="threads"):
        _submit_with_threads(harness, local_threads, global_threads)
    assert harness.controller.counters.launches == launches
    harness.controller.close()


def _wmma_spec(dtype: AmdElementwiseDType = AmdElementwiseDType.BF16) -> AmdWmmaMatmulSpec:
    va = AMD_QUEUE_VIRTUAL_ADDRESS - 4 * PAGE_TABLE_SIZE
    batch, m, n, k = 2, 130, 65, 40
    return AmdWmmaMatmulSpec(
        dtype,
        batch,
        m,
        n,
        k,
        AmdMatmulOperand(va - (1 << 20), (m * k, k, 1)),
        AmdMatmulOperand(va - (2 << 20), (0, 1, k)),
        AmdMatmulOperand(va - (3 << 20), (m * n, n, 1)),
    )


def test_wmma_matmul_dispatches_128_thread_groups_with_its_own_arguments() -> None:
    harness = _harness()
    kernel = _kernel(group_segment_size=WMMA_MATMUL_LDS_BYTES, kernarg_segment_size=256)
    spec = _wmma_spec()
    dispatch = harness.controller.execute_wmma_matmul(kernel, spec)
    global_threads, local_threads = wmma_matmul_launch(spec)
    assert local_threads == 128
    assert dispatch.local_size == (local_threads, 1, 1)
    assert dispatch.global_size == (global_threads, 1, 1)
    assert global_threads == 2 * 2 * 1 * local_threads  # batch 2, two row tiles, one column
    kernarg_writes = [
        data
        for kind, address, data in harness.fake.events
        if kind == "write" and address == _BAR0_BASE + _KERNARG_PHYSICAL
    ]
    assert kernarg_writes == [wmma_matmul_kernargs(kernel, spec)]
    harness.controller.close()


def test_wmma_matmul_rejects_bad_specs_and_kernels_before_any_side_effect() -> None:
    harness = _harness()
    kernel = _kernel(group_segment_size=WMMA_MATMUL_LDS_BYTES, kernarg_segment_size=256)
    with pytest.raises(ValueError, match="BF16 or FP16"):
        harness.controller.execute_wmma_matmul(kernel, _wmma_spec(AmdElementwiseDType.FP32))
    with pytest.raises(AmdQueueStateError, match="LDS"):
        harness.controller.execute_wmma_matmul(replace(kernel, group_segment_size=0), _wmma_spec())
    with pytest.raises(AmdQueueStateError, match="kernarg"):
        harness.controller.execute_wmma_matmul(
            replace(kernel, kernarg_segment_size=64), _wmma_spec()
        )
    assert harness.controller.counters.launches == 0
    assert harness.fake.events == []
    harness.controller.close()


def _gemv_spec(dtype: AmdElementwiseDType = AmdElementwiseDType.BF16) -> AmdGemvSpec:
    va = AMD_QUEUE_VIRTUAL_ADDRESS - 4 * PAGE_TABLE_SIZE
    return AmdGemvSpec(dtype, 33, 40, va - (1 << 20), va - (2 << 20), va - (3 << 20))


def test_gemv_dispatches_one_wave_per_row_with_its_own_arguments() -> None:
    harness = _harness()
    kernel = _kernel(group_segment_size=GEMV_LDS_BYTES, kernarg_segment_size=256)
    spec = _gemv_spec()
    dispatch = harness.controller.execute_gemv(kernel, spec)
    global_threads, local_threads = gemv_launch(spec)
    assert dispatch.local_size == (local_threads, 1, 1)
    assert dispatch.global_size == (global_threads, 1, 1)
    assert global_threads == 2 * local_threads  # 33 rows need a second group of 32
    kernarg_writes = [
        data
        for kind, address, data in harness.fake.events
        if kind == "write" and address == _BAR0_BASE + _KERNARG_PHYSICAL
    ]
    assert kernarg_writes == [gemv_kernargs(kernel, spec)]
    harness.controller.close()


def test_gemv_rejects_bad_specs_and_kernels_before_any_side_effect() -> None:
    harness = _harness()
    kernel = _kernel(group_segment_size=GEMV_LDS_BYTES, kernarg_segment_size=256)
    with pytest.raises(ValueError, match="BF16 or FP16"):
        harness.controller.execute_gemv(kernel, _gemv_spec(AmdElementwiseDType.FP32))
    with pytest.raises(AmdQueueStateError, match="LDS"):
        harness.controller.execute_gemv(replace(kernel, group_segment_size=0), _gemv_spec())
    with pytest.raises(AmdQueueStateError, match="kernarg"):
        harness.controller.execute_gemv(replace(kernel, kernarg_segment_size=16), _gemv_spec())
    assert harness.controller.counters.launches == 0
    assert harness.fake.events == []
    harness.controller.close()


def _rows_matmul_spec(dtype: AmdElementwiseDType = AmdElementwiseDType.BF16) -> AmdRowsMatmulSpec:
    va = AMD_QUEUE_VIRTUAL_ADDRESS - 4 * PAGE_TABLE_SIZE
    return AmdRowsMatmulSpec(dtype, 5, 33, 40, va - (1 << 20), va - (2 << 20), va - (3 << 20))


def test_rows_matmul_dispatches_one_group_per_16_weight_rows_with_its_own_arguments() -> None:
    harness = _harness()
    kernel = _kernel(group_segment_size=ROWS_MATMUL_LDS_BYTES, kernarg_segment_size=256)
    spec = _rows_matmul_spec()
    dispatch = harness.controller.execute_rows_matmul(kernel, spec)
    global_threads, local_threads = rows_matmul_launch(spec)
    assert dispatch.local_size == (local_threads, 1, 1)
    assert dispatch.global_size == (global_threads, 1, 1)
    assert global_threads == 3 * local_threads  # 33 weight rows need three groups of 16
    kernarg_writes = [
        data
        for kind, address, data in harness.fake.events
        if kind == "write" and address == _BAR0_BASE + _KERNARG_PHYSICAL
    ]
    assert kernarg_writes == [rows_matmul_kernargs(kernel, spec)]
    harness.controller.close()


def test_rows_matmul_rejects_bad_specs_and_kernels_before_any_side_effect() -> None:
    harness = _harness()
    kernel = _kernel(group_segment_size=ROWS_MATMUL_LDS_BYTES, kernarg_segment_size=256)
    spec = _rows_matmul_spec()
    with pytest.raises(ValueError, match="BF16 or FP16"):
        harness.controller.execute_rows_matmul(kernel, _rows_matmul_spec(AmdElementwiseDType.FP32))
    with pytest.raises(AmdQueueStateError, match="LDS"):
        harness.controller.execute_rows_matmul(replace(kernel, group_segment_size=0), spec)
    with pytest.raises(AmdQueueStateError, match="kernarg"):
        harness.controller.execute_rows_matmul(replace(kernel, kernarg_segment_size=16), spec)
    assert harness.controller.counters.launches == 0
    assert harness.fake.events == []
    harness.controller.close()


def _custom_kernel(**changes: object) -> AmdKernelImage:
    return _kernel(
        kernarg_segment_size=16,
        kernel_code_properties=(
            KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32
            | KernelCodeProperties.ENABLE_SGPR_KERNARG_SEGMENT_PTR
        ),
        **changes,
    )


def test_execute_custom_supports_all_wave32_1d_sizes_and_3d_pm4_encoding() -> None:
    harness = _harness()
    buf_va = AMD_QUEUE_VIRTUAL_ADDRESS - 4 * PAGE_TABLE_SIZE
    kern = _custom_kernel()

    for local in (32, 96, 384, 512, 768, 1024):
        dispatch = harness.controller.execute_custom(
            AmdCustomLaunchSpec(
                kernel=kern,
                kernargs=struct.pack("<QQ", buf_va, local),
                global_threads=local * 2,
                local_threads=local,
                write_spans=((buf_va, 4096),),
                kernel_name=f"wg_{local}",
            )
        )
        assert dispatch.local_size == (local, 1, 1)
        assert dispatch.global_size == (local * 2, 1, 1)
        assert dispatch.workgroup_counts == (2, 1, 1)

    spec_3d = AmdCustomLaunchSpec(
        kernel=kern,
        kernargs=struct.pack("<QQ", buf_va, 512),
        global_size=(64, 48, 6),
        local_size=(16, 16, 2),
        write_spans=((buf_va, 4096),),
        kernel_name="tile_3d_512",
    )
    wptr_before = harness.controller._wptr
    dispatch_3d = harness.controller.execute_custom(spec_3d)
    assert dispatch_3d.global_size == (64, 48, 6)
    assert dispatch_3d.local_size == (16, 16, 2)
    assert dispatch_3d.workgroup_counts == (4, 3, 3)
    ring_slice = harness.fake.ring_words(wptr_before, harness.controller._wptr - wptr_before)
    assert _count_subsequence(ring_slice, (0, 0, 0, 16, 16, 2, 0, 0)) == 1
    assert _count_subsequence(ring_slice, (4, 3, 3, (1 << 0) | (1 << 2) | (1 << 15))) == 1

    # Reject Y/Z grid > 65,535 before any device writes.
    events_before = list(harness.fake.events)
    with pytest.raises(ValueError, match="65535"):
        harness.controller.execute_custom(
            replace(spec_3d, global_size=(32, 65536 * 2, 1), local_size=(32, 2, 1))
        )
    assert harness.fake.events == events_before
    harness.controller.close()

    # Batched + StreamGraph 3D 1,024-thread encoding.
    batched_harness, batch_fake = _batched_harness(batch=2)
    spec_1024 = replace(spec_3d, global_size=(64, 32, 4), local_size=(32, 16, 2))
    batched_harness.controller.execute_custom(spec_3d, wait=False)
    batched_harness.controller.execute_custom(spec_1024, wait=False)
    arena_raw = batch_fake.load(_BAR0_BASE + batch_fake.arena_physical, 1024)
    arena_words = tuple(
        int.from_bytes(arena_raw[i : i + 4], "little") for i in range(0, len(arena_raw), 4)
    )
    assert _count_subsequence(arena_words, (0, 0, 0, 16, 16, 2, 0, 0)) == 1
    assert _count_subsequence(arena_words, (0, 0, 0, 32, 16, 2, 0, 0)) == 1
    batched_harness.controller.synchronize()
    batched_harness.controller.close()

    graph_harness = _graph_harness()
    graph = StreamGraph(1)
    graph_harness.controller.begin_capture(graph)
    graph_harness.controller.execute_custom(spec_3d, wait=False)
    graph_harness.controller.execute_custom(spec_1024, wait=False)
    graph_harness.controller.end_capture(graph, _graph_allocator(graph_harness))
    assert _count_subsequence(graph.command_words, (0, 0, 0, 16, 16, 2, 0, 0)) == 1
    assert _count_subsequence(graph.command_words, (0, 0, 0, 32, 16, 2, 0, 0)) == 1
    assert _count_subsequence(graph.command_words, (4, 3, 3, (1 << 0) | (1 << 2) | (1 << 15))) == 1
    assert _count_subsequence(graph.command_words, (2, 2, 2, (1 << 0) | (1 << 2) | (1 << 15))) == 1
    graph_harness.controller.close()


def test_execute_custom_accepts_128kib_eager_and_rejects_oversized_eager() -> None:
    harness = _graph_harness()
    controller = harness.controller
    buf_va = AMD_QUEUE_VIRTUAL_ADDRESS - 4 * PAGE_TABLE_SIZE

    image_128k = b"\x11\x22\x33\x44" * ((128 * 1024) // 4)
    spec_128k = AmdCustomLaunchSpec(
        kernel=_custom_kernel(image=image_128k),
        kernargs=struct.pack("<QQ", buf_va, 128),
        global_threads=1024,
        local_threads=1024,
        write_spans=((buf_va, 4096),),
        kernel_name="eager_128k",
    )
    dispatch_128k = controller.execute_custom(spec_128k)
    assert dispatch_128k.local_size == (1024, 1, 1)

    image_128k_plus_4 = image_128k + b"\x99\x88\x77\x66"
    spec_over = replace(spec_128k, kernel=_custom_kernel(image=image_128k_plus_4))
    events_before = list(harness.fake.events)
    with pytest.raises(ValueError, match=f"exceeds {AMD_CUSTOM_MAX_IMAGE_BYTES}"):
        controller.execute_custom(spec_over)
    with pytest.raises(AmdQueueStateError, match="exceeds slot capacity"):
        controller.execute_custom(spec_over, validated=True)
    assert harness.fake.events == events_before
    controller.close()


def test_execute_custom_captures_and_replays_200kib_megakernel_in_graph() -> None:
    harness = _graph_harness()
    controller = harness.controller
    buf_va = AMD_QUEUE_VIRTUAL_ADDRESS - 4 * PAGE_TABLE_SIZE

    image_200k = b"\x55\x66\x77\x88" * ((200 * 1024) // 4)
    args_0 = struct.pack("<QQ", buf_va, 0xCAFEBABE)
    args_1 = struct.pack("<QQ", buf_va, 0xDEADBEEF)
    spec_200k = AmdCustomLaunchSpec(
        kernel=_custom_kernel(image=image_200k),
        kernargs=args_0,
        global_size=(64, 32, 2),
        local_size=(32, 16, 2),
        write_spans=((buf_va, 4096),),
        kernel_name="graph_megakernel_200k",
    )
    with pytest.raises(ValueError, match="exceeds 131072"):
        controller.execute_custom(spec_200k)

    allocated_blocks: list[tuple[int, int, int]] = []
    next_virtual = [_GRAPH_VIRTUAL_BASE]

    def tracking_allocate(nbytes: int) -> tuple[int, int]:
        mapped = (nbytes + PAGE_TABLE_SIZE - 1) & -PAGE_TABLE_SIZE
        physical = harness.allocator.alloc(mapped, align=PAGE_TABLE_SIZE)
        virtual = next_virtual[0]
        next_virtual[0] += mapped
        allocated_blocks.append((virtual, physical, nbytes))
        return virtual, physical

    graph = StreamGraph(1)
    controller.begin_capture(graph)
    controller.execute_custom(spec_200k, wait=False)
    controller.execute_custom(replace(spec_200k, kernargs=args_1), wait=False)
    controller.end_capture(graph, tracking_allocate)

    assert graph.image_bytes >= 200 * 1024
    assert len(allocated_blocks) == 3
    image_virtual, image_physical, _ = allocated_blocks[0]
    kernarg_virtual, kernarg_physical, _ = allocated_blocks[1]
    assert image_virtual == _GRAPH_VIRTUAL_BASE
    assert graph.kernarg_virtual == kernarg_virtual
    assert graph.kernarg_offsets == (64, 128)
    assert harness.fake.load(_BAR0_BASE + image_physical, len(image_200k)) == image_200k
    assert harness.fake.load(_BAR0_BASE + kernarg_physical + 64, 16) == args_0
    assert harness.fake.load(_BAR0_BASE + kernarg_physical + 128, 16) == args_1

    controller.replay(graph)
    token = controller.record_event()
    controller.synchronize()
    assert controller.event_query(token)
    assert controller.counters.graph_replays == 1
    assert controller.counters.graph_launches == 2
    controller.close()


def test_mark_sdma_write_emits_full_acquire_mem_once_without_in_stream_visibility() -> None:
    harness = _harness(options=StreamOptions(in_stream_visibility=False, async_submit=False))
    controller = harness.controller
    full_acquire = encode_full_acquire_mem()

    first = _execute_add(harness)
    first_words = harness.fake.ring_words(0, first.wptr)
    assert first_words == encode_dispatch(first.dispatch)
    assert _count_subsequence(first_words, full_acquire) == 0

    controller.mark_sdma_write()
    with pytest.raises(ValueError, match="element_count"):
        _execute_add(harness, element_count=0)

    second = _execute_add(harness)
    second_words = harness.fake.ring_words(first.wptr, second.wptr - first.wptr)
    assert second_words == (
        *encode_cs_partial_flush(),
        *full_acquire,
        *encode_dispatch(second.dispatch),
    )
    assert _count_subsequence(second_words, full_acquire) == 1

    third = _execute_add(harness)
    third_words = harness.fake.ring_words(second.wptr, third.wptr - second.wptr)
    assert third_words == encode_dispatch(third.dispatch)
    assert _count_subsequence(third_words, full_acquire) == 0
    controller.close()


def test_mark_sdma_write_survives_ring_recycle_and_clears_on_graph_replay() -> None:
    harness = _harness(options=StreamOptions(in_stream_visibility=False, async_submit=False))
    controller = harness.controller
    full_acquire = encode_full_acquire_mem()

    _execute_add(harness)
    controller._wptr = _RING_DWORD_COUNT - 5
    controller.mark_sdma_write()

    recycled = _execute_add(harness, _kernel(image=_SECOND_IMAGE))
    assert controller.counters.queue_recycles == 1
    recycled_words = harness.fake.ring_words(0, recycled.wptr)
    assert recycled_words == (
        *encode_cs_partial_flush(),
        *full_acquire,
        *encode_dispatch(recycled.dispatch),
    )

    graph = _captured_graph(harness, launches=2)
    controller.mark_sdma_write()
    wptr_before_replay = controller._wptr
    controller.replay(graph)
    replay_words = harness.fake.ring_words(
        wptr_before_replay, controller._wptr - wptr_before_replay
    )
    assert _count_subsequence(replay_words, full_acquire) == 1
    controller.synchronize()

    wptr_before_after = controller._wptr
    after = _execute_add(harness)
    after_words = harness.fake.ring_words(wptr_before_after, after.wptr - wptr_before_after)
    assert after_words == encode_dispatch(after.dispatch)
    assert _count_subsequence(after_words, full_acquire) == 0
    controller.close()


def _arena_batch_words(fake: _BatchSession, batch_index: int) -> tuple[int, ...]:
    ib = fake.ring_words(batch_index * 4, 4)
    address = ib[1] | (ib[2] << 32)
    dword_count = ib[3] & 0xFFFFF
    physical = _BAR0_BASE + fake.arena_physical + (address - fake.arena_virtual)
    raw = fake.load(physical, dword_count * 4)
    return tuple(int.from_bytes(raw[i : i + 4], "little") for i in range(0, len(raw), 4))


def test_mark_sdma_write_emits_full_acquire_mem_once_in_batched_arena() -> None:
    harness, fake = _batched_harness(batch=4, in_stream=False)
    controller = harness.controller
    full_acquire = encode_full_acquire_mem()

    controller.mark_sdma_write()
    first_batch = [_execute_add(harness, wait=False) for _ in range(4)]
    first_expected: list[int] = [*encode_cs_partial_flush(), *full_acquire]
    for result in first_batch:
        first_expected.extend((*encode_cs_partial_flush(), *encode_dispatch(result.dispatch)))
    first_words = _arena_batch_words(fake, 0)
    assert first_words == tuple(first_expected)
    assert _count_subsequence(first_words, full_acquire) == 1

    second_batch = [_execute_add(harness, wait=False) for _ in range(4)]
    second_expected: list[int] = []
    for result in second_batch:
        second_expected.extend((*encode_cs_partial_flush(), *encode_dispatch(result.dispatch)))
    second_words = _arena_batch_words(fake, 1)
    assert second_words == tuple(second_expected)
    assert _count_subsequence(second_words, full_acquire) == 0

    d0 = _execute_add(harness, wait=False)
    controller.mark_sdma_write()
    d1 = _execute_add(harness, wait=False)
    d2 = _execute_add(harness, wait=False)
    d3 = _execute_add(harness, wait=False)
    third_expected = (
        *encode_cs_partial_flush(),
        *encode_dispatch(d0.dispatch),
        *encode_cs_partial_flush(),
        *full_acquire,
        *encode_cs_partial_flush(),
        *encode_dispatch(d1.dispatch),
        *encode_cs_partial_flush(),
        *encode_dispatch(d2.dispatch),
        *encode_cs_partial_flush(),
        *encode_dispatch(d3.dispatch),
    )
    third_words = _arena_batch_words(fake, 2)
    assert third_words == third_expected
    assert _count_subsequence(third_words, full_acquire) == 1
    controller.synchronize()
    controller.close()


def test_mark_sdma_write_with_in_stream_visibility_batched_start_and_mid_batch() -> None:
    harness, fake = _batched_harness(batch=3, in_stream=True)
    controller = harness.controller
    full_acquire = encode_full_acquire_mem()
    hdp_barrier = encode_hdp_flush_barrier(controller._nbif)

    controller.mark_sdma_write()
    first_batch = [_execute_add(harness, wait=False) for _ in range(3)]
    assert controller._sdma_gl2_dirty is False
    first_expected: list[int] = list(hdp_barrier)
    for result in first_batch:
        first_expected.extend((*encode_cs_partial_flush(), *encode_dispatch(result.dispatch)))
    first_words = _arena_batch_words(fake, 0)
    assert first_words == tuple(first_expected)
    assert _count_subsequence(first_words, full_acquire) == 1

    d0 = _execute_add(harness, wait=False)
    controller.mark_sdma_write()
    d1 = _execute_add(harness, wait=False)
    d2 = _execute_add(harness, wait=False)
    assert controller._sdma_gl2_dirty is False
    second_expected = (
        *hdp_barrier,
        *encode_cs_partial_flush(),
        *encode_dispatch(d0.dispatch),
        *encode_cs_partial_flush(),
        *full_acquire,
        *encode_cs_partial_flush(),
        *encode_dispatch(d1.dispatch),
        *encode_cs_partial_flush(),
        *encode_dispatch(d2.dispatch),
    )
    second_words = _arena_batch_words(fake, 1)
    assert second_words == second_expected
    assert _count_subsequence(second_words, full_acquire) == 2
    controller.synchronize()
    controller.close()


_READ_SECONDS = 150e-6
_REPLAY_SECONDS = 0.4
_BACKOFF = CompletionBackoff()
_FLAT_OUT_POLLS = _REPLAY_SECONDS / _READ_SECONDS


class _FakeClock:
    """Stand in for the wait loop's clock: sleeping and reading are what move time on."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[tuple[float, float]] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append((self.now, seconds))
        self.now += seconds


class _TimedSession(_LaggingSession):
    """Finish each submission ``run_seconds`` after the work ahead of it, on the fake clock."""

    def __init__(self, clock: _FakeClock) -> None:
        super().__init__(advance_on_read=False)
        self.clock = clock
        self.run_seconds = 0.0
        self.due: list[tuple[float, int]] = []
        self.completion_reads = 0

    @override
    def _complete_dispatch(self, wptr: int) -> None:
        super()._complete_dispatch(wptr)
        busy_until = max([self.clock.now, *(at for at, _ in self.due)])
        self.due.append((busy_until + self.run_seconds, self.submitted[-1]))

    @override
    def pcie_mem_read(self, address: int, size: int) -> bytes:
        if address != self.completion_address:
            return super().pcie_mem_read(address, size)
        # A read reports what was true when it began.
        for at, value in self.due:
            if at <= self.clock.now:
                self.finish_through(value)
        self.due = [(at, value) for at, value in self.due if at > self.clock.now]
        self.completion_reads += 1
        self.clock.now += _READ_SECONDS
        return super().pcie_mem_read(address, size)


def _timed_harness(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[_Harness, _TimedSession, _FakeClock]:
    clock = _FakeClock()
    monkeypatch.setattr(persistent_module, "monotonic", clock.monotonic)
    monkeypatch.setattr(persistent_module, "sleep", clock.sleep)
    fake = _TimedSession(clock)
    return _graph_harness(fake=fake), fake, clock


def _replay(
    harness: _Harness, fake: _TimedSession, graph: StreamGraph, seconds: float = _REPLAY_SECONDS
) -> float:
    """Queue ``graph`` as work taking ``seconds``; return when it finishes if nothing is ahead."""
    fake.run_seconds = seconds
    harness.controller.replay(graph)
    fake.run_seconds = 0.0
    return fake.clock.now + seconds


def _replay_and_wait(
    harness: _Harness,
    fake: _TimedSession,
    graph: StreamGraph,
    *,
    seconds: float = _REPLAY_SECONDS,
    timeout: float = 1.0,
) -> tuple[int, float]:
    """Replay ``graph`` as work taking ``seconds``; return reads made and how late it was seen."""
    polls = harness.controller.counters.completion_polls
    finishes_at = _replay(harness, fake, graph, seconds)
    harness.controller.synchronize(timeout=timeout)
    return harness.controller.counters.completion_polls - polls, fake.clock.now - finishes_at


def _first_sleep(learned: float) -> float:
    """Return the sleep after the first read of a replay expected to take ``learned``."""
    return (learned - _BACKOFF.warm_seconds - _READ_SECONDS) / 2


def _timed_graph(harness: _Harness, fake: _TimedSession) -> tuple[StreamGraph, float]:
    """Return a graph that has been replayed once, and the duration that taught it."""
    graph = _captured_graph(harness)
    _replay_and_wait(harness, fake, graph)
    learned = graph.replay_seconds
    assert learned is not None
    fake.clock.sleeps.clear()
    return graph, learned


def test_the_first_replay_is_polled_flat_out_and_teaches_the_graph_its_duration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness, fake, clock = _timed_harness(monkeypatch)
    graph = _captured_graph(harness)
    reads_before = fake.completion_reads

    polls, late = _replay_and_wait(harness, fake, graph)

    assert clock.sleeps == []
    assert polls == pytest.approx(_FLAT_OUT_POLLS, abs=2)
    # Every read of the completion word is counted.
    assert polls == fake.completion_reads - reads_before
    assert 0 <= late <= 2 * _READ_SECONDS
    assert graph.replay_seconds == pytest.approx(_REPLAY_SECONDS + late)
    # Holding on to a finished replay would keep a reset graph's recorded launches alive.
    assert harness.controller._replay_in_flight is None


def test_a_replay_the_graph_has_timed_stays_off_the_bus_until_the_warm_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness, fake, clock = _timed_harness(monkeypatch)
    graph, learned = _timed_graph(harness, fake)
    started = clock.now

    polls, late = _replay_and_wait(harness, fake, graph)

    quiet = learned - _BACKOFF.warm_seconds
    assert clock.sleeps[0][1] == pytest.approx(_first_sleep(learned))
    assert polls < _FLAT_OUT_POLLS / 8
    assert 0 <= late <= 2 * _READ_SECONDS
    # Nothing sleeps once the replay is within the warm-up of being due.
    assert all(at + seconds <= started + quiet for at, seconds in clock.sleeps)
    assert graph.replay_seconds == pytest.approx(_REPLAY_SECONDS + late)


def test_a_slower_replay_raises_the_expectation_a_little_and_a_faster_one_resets_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness, fake, _ = _timed_harness(monkeypatch)
    graph, learned = _timed_graph(harness, fake)

    _replay_and_wait(harness, fake, graph, seconds=5 * _REPLAY_SECONDS, timeout=5.0)
    assert graph.replay_seconds == pytest.approx(learned + _BACKOFF.warm_seconds / 2)

    _, late = _replay_and_wait(harness, fake, graph, seconds=_REPLAY_SECONDS / 2)
    # Finishing early is seen within half of how early it was.
    assert 0.001 < late <= _REPLAY_SECONDS / 4
    assert graph.replay_seconds == pytest.approx(_REPLAY_SECONDS / 2 + late)


def test_a_replay_queued_behind_other_work_does_not_teach_its_duration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness, fake, _ = _timed_harness(monkeypatch)
    graph = _captured_graph(harness)
    fake.run_seconds = _REPLAY_SECONDS
    _execute_add(harness, wait=False)

    polls, late = _replay_and_wait(harness, fake, graph)

    assert polls > 1
    # It ran after the work ahead of it, and the wait saw both finish.
    assert 0 <= late - _REPLAY_SECONDS <= 2 * _READ_SECONDS
    assert graph.replay_seconds is None


def test_a_wait_that_arrives_after_the_replay_finished_teaches_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness, fake, clock = _timed_harness(monkeypatch)
    graph = _captured_graph(harness)
    _replay(harness, fake, graph)
    clock.now += 5 * _REPLAY_SECONDS

    harness.controller.synchronize()

    assert clock.sleeps == []
    assert graph.replay_seconds is None


def test_work_queued_behind_a_replay_waits_out_the_replay_and_is_then_polled_flat_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness, fake, clock = _timed_harness(monkeypatch)
    graph, learned = _timed_graph(harness, fake)
    tail_seconds = 0.2

    replay_done = _replay(harness, fake, graph)
    fake.run_seconds = tail_seconds
    _execute_add(harness, wait=False)
    harness.controller.synchronize()

    # The tail cannot finish before the replay, so the replay's quiet stretch applies.
    assert clock.sleeps[0][1] == pytest.approx(_first_sleep(learned))
    # Nothing says how long the tail takes, so nothing sleeps once the replay is done.
    assert all(at < replay_done for at, _ in clock.sleeps)
    assert clock.now - (replay_done + tail_seconds) <= 2 * _READ_SECONDS
    # The wait covered more than the graph, so it says nothing about the graph.
    assert graph.replay_seconds == learned


def test_work_after_a_replay_seen_finished_elsewhere_is_not_slowed_by_its_expectation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness, fake, clock = _timed_harness(monkeypatch)
    graph, _ = _timed_graph(harness, fake)
    _replay(harness, fake, graph)
    clock.now += 5 * _REPLAY_SECONDS
    token = harness.controller.record_event()
    assert harness.controller.event_query(token)

    fake.run_seconds = _REPLAY_SECONDS
    started = clock.now
    _execute_add(harness)

    assert clock.sleeps == []
    assert clock.now - started <= _REPLAY_SECONDS + 2 * _READ_SECONDS


def test_eager_work_is_never_slept_on(monkeypatch: pytest.MonkeyPatch) -> None:
    harness, fake, clock = _timed_harness(monkeypatch)

    fake.run_seconds = _REPLAY_SECONDS
    started = clock.now
    _execute_add(harness)

    assert clock.sleeps == []
    assert clock.now - started <= _REPLAY_SECONDS + 2 * _READ_SECONDS


def test_a_wait_gives_up_at_its_deadline_even_when_the_replay_is_expected_to_take_longer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness, fake, clock = _timed_harness(monkeypatch)
    graph, _ = _timed_graph(harness, fake)
    polls = harness.controller.counters.completion_polls
    timeout = _REPLAY_SECONDS / 2

    _replay(harness, fake, graph, seconds=100.0)
    started = clock.now
    with pytest.raises(
        AmdQueueTimeoutError, match=r"dispatch completion .* was not observed within 0\.200"
    ):
        harness.controller.synchronize(timeout=timeout)

    # The quiet stretch would have slept past the deadline; the last read is at it.
    assert timeout <= clock.now - started <= timeout + 2 * _READ_SECONDS
    assert harness.controller.counters.completion_polls > polls
    with pytest.raises(AmdQueueStateError, match="quarantined"):
        _execute_add(harness)


def test_work_queued_ahead_of_a_replay_is_not_held_up_by_the_replay_s_expectation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness, fake, clock = _timed_harness(monkeypatch)
    graph, _ = _timed_graph(harness, fake)
    ahead_seconds = 0.1

    fake.run_seconds = ahead_seconds
    _execute_add(harness, wait=False)
    ahead = harness.controller.record_event()
    ahead_done = clock.now + ahead_seconds
    _replay(harness, fake, graph)
    harness.controller.event_wait(ahead)

    # The replay's quiet stretch says nothing about what runs before it.
    assert clock.sleeps == []
    assert clock.now - ahead_done <= 2 * _READ_SECONDS


def test_a_replay_that_finishes_early_stops_holding_up_the_work_behind_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness, fake, clock = _timed_harness(monkeypatch)
    graph, learned = _timed_graph(harness, fake)
    early_seconds, tail_seconds = 0.1, 0.2

    tail_done = _replay(harness, fake, graph, seconds=early_seconds) + tail_seconds
    fake.run_seconds = tail_seconds
    _execute_add(harness, wait=False)
    harness.controller.synchronize()

    # One sleep on the stale expectation; the read after it shows the replay done.
    assert [seconds for _, seconds in clock.sleeps] == [pytest.approx(_first_sleep(learned))]
    assert clock.now - tail_done <= 2 * _READ_SECONDS


def test_a_wait_that_starts_late_still_times_the_replay_from_its_submission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness, fake, clock = _timed_harness(monkeypatch)
    graph = _captured_graph(harness)

    _replay(harness, fake, graph)
    clock.now += _REPLAY_SECONDS / 4
    harness.controller.synchronize()

    assert graph.replay_seconds == pytest.approx(_REPLAY_SECONDS, abs=2 * _READ_SECONDS)
