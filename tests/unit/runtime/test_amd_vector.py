import math
import struct
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

import pytest
import torch
import torch.nn.functional as F  # noqa: N812 - PyTorch convention
from typing_extensions import override

import chestnut_runtime.amd_vector as amd_vector_module
from chestnut_runtime import (
    AMD_QUEUE_EOP_SIZE,
    AMD_QUEUE_RING_SIZE,
    AMD_QUEUE_VIRTUAL_ADDRESS,
    GC_HW_ID,
    NBIF_HW_ID,
    SCRATCH_PHYSICAL_BASE,
    AmdConvSpec,
    AmdElementwiseDType,
    AmdElementwiseOperation,
    AmdKernelImage,
    AmdMatmulSpec,
    AmdQueueStateError,
    AmdRandomSpec,
    AmdVectorController,
    BlockState,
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
    plan_amd_scratch_carve_out,
    plan_mqd,
    run_amd_elementwise,
)
from chestnut_runtime.amd_page_tables import PAGE_TABLE_ENTRIES, PAGE_TABLE_SIZE
from chestnut_runtime.amd_vector import _elementwise_kernel_source
from tests.unit.runtime import StubPciTransport

if TYPE_CHECKING:
    from chestnut_pci.usb_session import ReadableBuffer
    from chestnut_runtime.amd_discovery import AmdDiscovery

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
_INPUT_A = struct.pack("<256f", *(float(i) for i in range(256)))
_INPUT_B = struct.pack("<256f", *(float(255 - i) for i in range(256)))
_EXPECTED_OUTPUT = tuple(255.0 for _ in range(256))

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
    def __init__(self) -> None:
        self._bytes: dict[int, int] = {}
        self.events: list[_Event] = []
        self.completion_address = 0
        self.a_address = 0
        self.b_address = 0
        self.output_address = 0
        self.operation = AmdElementwiseOperation.ADD
        self.element_count = 256
        self.active_address = _BAR5_BASE + _offset(_GC_BASE0, _ACTIVE_OFFSET)
        self.dequeue_address = _BAR5_BASE + _offset(_GC_BASE0, _DEQUEUE_OFFSET)
        self.doorbell_address = _BAR2_BASE + _DOORBELL_OFFSET
        self.store(_BAR5_BASE + _offset(_NBIF_BASE2, _HDP_REMAP_OFFSET), _u32(_HDP_TARGET))

    def store(self, address: int, data: bytes) -> None:
        for offset, value in enumerate(data):
            self._bytes[address + offset] = value

    def load(self, address: int, size: int) -> bytes:
        return bytes(self._bytes.get(address + offset, 0) for offset in range(size))

    def _execute(self) -> None:
        count = self.element_count
        input_a = struct.unpack(f"<{count}f", self.load(self.a_address, count * 4))
        input_b = struct.unpack(f"<{count}f", self.load(self.b_address, count * 4))
        match self.operation:
            case AmdElementwiseOperation.ADD:
                values = (a + b for a, b in zip(input_a, input_b, strict=True))
            case AmdElementwiseOperation.MUL:
                values = (a * b for a, b in zip(input_a, input_b, strict=True))
            case AmdElementwiseOperation.RELU:
                values = (a if not (a < 0.0) else 0.0 for a in input_a)
            case AmdElementwiseOperation.THRESHOLD_BACKWARD:
                values = (
                    a if not (b <= 0.0) else 0.0 for a, b in zip(input_a, input_b, strict=True)
                )
            case AmdElementwiseOperation.RANDOM_UNIFORM | AmdElementwiseOperation.RANDOM_NORMAL:
                values = (0.0 for _ in range(count))
            case _:
                raise AssertionError
        self.store(self.output_address, struct.pack(f"<{count}f", *values))
        self.store(self.completion_address, _u32(_COMPLETION_VALUE))

    @override
    def pcie_mem_read(self, address: int, size: int) -> bytes:
        self.events.append(_read(address, size))
        return self.load(address, size)

    @override
    def pcie_mem_write(self, address: int, data: "ReadableBuffer") -> None:
        raw = self._to_bytes(data)
        self.events.append(_write(address, raw))
        self.store(address, raw)
        if address == self.doorbell_address:
            self._execute()
        if address == self.dequeue_address:
            self.store(self.active_address, _u32(0))


@dataclass(slots=True)
class _Harness:
    controller: AmdVectorController
    fake: _FakeSession
    memory: FakePageTableMemory
    allocator: TLSFAllocator
    flushes: list[str]


def _harness() -> _Harness:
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
    fake = _FakeSession()
    fake.completion_address = _BAR0_BASE + selected.physical_address + 4 * PAGE_TABLE_SIZE
    fake.a_address = _BAR0_BASE + selected.physical_address + 6 * PAGE_TABLE_SIZE
    fake.b_address = _BAR0_BASE + selected.physical_address + 7 * PAGE_TABLE_SIZE
    fake.output_address = _BAR0_BASE + selected.physical_address + 8 * PAGE_TABLE_SIZE
    bars = (
        PciBarInfo(0, _BAR0_BASE, _VRAM_SIZE, prefetch=True, is_64bit=True),
        PciBarInfo(2, _BAR2_BASE, PAGE_TABLE_SIZE, prefetch=False, is_64bit=False),
        PciBarInfo(5, _BAR5_BASE, 64 << 20, prefetch=False, is_64bit=False),
    )
    vram, doorbell, mmio = (MmioRegion(bar=bar, session=fake) for bar in bars)
    flushes: list[str] = []
    controller = AmdVectorController(
        memory,
        carve_out,
        root_physical_address=_ROOT,
        gc=_ip(GC_HW_ID, IpVersion(12, 0, 0), (_GC_BASE0, _GC_BASE1)),
        nbif=_ip(NBIF_HW_ID, IpVersion(6, 3, 1), (0, 0, _NBIF_BASE2)),
        vram=vram,
        doorbell=doorbell,
        mmio=mmio,
        gc_flush=lambda: flushes.append("gc"),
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


def test_vector_upload_dispatch_readback_and_exact_cleanup_order() -> None:
    harness = _harness()
    selected = SCRATCH_PHYSICAL_BASE
    mqd_physical = selected
    ring_physical = selected + PAGE_TABLE_SIZE
    pointer_physical = selected + 2 * PAGE_TABLE_SIZE
    completion_physical = selected + 4 * PAGE_TABLE_SIZE
    image_physical = selected + 5 * PAGE_TABLE_SIZE
    a_physical = selected + 6 * PAGE_TABLE_SIZE
    b_physical = selected + 7 * PAGE_TABLE_SIZE
    output_physical = selected + 8 * PAGE_TABLE_SIZE
    kernarg_physical = selected + 9 * PAGE_TABLE_SIZE
    ring_virtual = AMD_QUEUE_VIRTUAL_ADDRESS
    pointer_virtual = ring_virtual + PAGE_TABLE_SIZE
    eop_virtual = pointer_virtual + PAGE_TABLE_SIZE
    completion_virtual = eop_virtual + PAGE_TABLE_SIZE
    image_virtual = completion_virtual + PAGE_TABLE_SIZE
    a_virtual = image_virtual + PAGE_TABLE_SIZE
    b_virtual = a_virtual + PAGE_TABLE_SIZE
    output_virtual = b_virtual + PAGE_TABLE_SIZE
    kernarg_virtual = output_virtual + PAGE_TABLE_SIZE
    addresses = QueueAddresses(
        mqd_mc_address=mqd_physical,
        ring_virtual_address=ring_virtual,
        rptr_virtual_address=pointer_virtual,
        wptr_virtual_address=pointer_virtual + 8,
        eop_virtual_address=eop_virtual,
    )
    spec = DispatchSpec(
        program_base=image_virtual,
        entry_point=_ENTRY_POINT,
        kernarg_address=kernarg_virtual,
        completion_address=completion_virtual,
        rsrc1=0x00110022,
        rsrc2=0x00330084,
        rsrc3=0x00550066,
        global_size=(256, 1, 1),
        local_size=(64, 1, 1),
        wave32=True,
        completion_value=_COMPLETION_VALUE,
    )
    plan = plan_mqd(addresses, ring_size=AMD_QUEUE_RING_SIZE, eop_size=AMD_QUEUE_EOP_SIZE)
    commands = encode_dispatch(spec)
    kernargs = struct.pack("<QQQI", a_virtual, b_virtual, output_virtual, 256).ljust(0x2C, b"\0")
    kernargs += struct.pack("<III", 64, 1, 1)
    kernargs = kernargs.ljust(_KERNARG_SIZE, b"\0")

    result = harness.controller.execute(
        _kernel(),
        _INPUT_A,
        _INPUT_B,
        timeout=0.5,
        completion_value=_COMPLETION_VALUE,
    )

    expected = [
        _write(_BAR0_BASE + pointer_physical, bytes(16)),
        _write(_BAR0_BASE + completion_physical, _u32(0)),
        _write(_BAR0_BASE + image_physical, _IMAGE),
        _write(_BAR0_BASE + a_physical, _INPUT_A),
        _write(_BAR0_BASE + b_physical, _INPUT_B),
        _write(_BAR0_BASE + output_physical, bytes(256 * 4)),
        _write(_BAR0_BASE + kernarg_physical, kernargs),
        _write(_BAR0_BASE + mqd_physical, plan.mqd),
        *_expected_activation(addresses),
        _write(_BAR0_BASE + ring_physical, struct.pack(f"<{len(commands)}I", *commands)),
        _write(_BAR0_BASE + pointer_physical + 8, _u64(len(commands))),
        _write(_BAR2_BASE + _DOORBELL_OFFSET, _u64(len(commands))),
        _read(_BAR0_BASE + completion_physical),
        _read(_BAR0_BASE + output_physical, 256 * 4),
        _write(_BAR5_BASE + _offset(_GC_BASE1, _GRBM_OFFSET), _u32(_ME1_SELECTION)),
        _read(_BAR5_BASE + _offset(_GC_BASE0, _ACTIVE_OFFSET)),
        _write(_BAR5_BASE + _offset(_GC_BASE0, _DEQUEUE_OFFSET), _u32(2)),
        _write(_BAR5_BASE + _offset(_GC_BASE0, _SPI_RESET_OFFSET), _u32(1)),
        _read(_BAR5_BASE + _offset(_GC_BASE0, _ACTIVE_OFFSET)),
        _write(_BAR5_BASE + _offset(_GC_BASE1, _GRBM_OFFSET), _u32(0)),
    ]
    assert harness.fake.events == expected
    assert harness.flushes == ["gc", "mm"] * 10
    assert result.output == _EXPECTED_OUTPUT
    assert result.dispatch == spec
    assert result.wptr == len(commands)
    assert result.remaining_table_physical_addresses == (_ROOT,)
    assert kernargs[56:] == bytes(_KERNARG_SIZE - 56)
    _assert_released(harness)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"private_segment_size": 32}, "scratch private segment"),
        ({"enable_private_segment_sgpr": 1}, "scratch private segment"),
        ({"enable_dispatch_ptr": 2}, "dispatch pointer"),
        ({"wave32": False}, "requires a wave32"),
        ({"kernarg_segment_size": 24}, "kernarg size"),
        ({"kernarg_segment_size": 52}, "kernarg size"),
    ],
)
def test_unsupported_kernel_resources_have_no_device_side_effects(
    changes: dict[str, object], match: str
) -> None:
    harness = _harness()

    with pytest.raises(AmdQueueStateError, match=match):
        harness.controller.execute(_kernel(**changes), _INPUT_A, _INPUT_B)

    assert harness.fake.events == []
    assert harness.flushes == []
    _assert_released(harness)


@pytest.mark.parametrize("in_place", [False, True], ids=["out-of-place", "in-place"])
@pytest.mark.parametrize(
    "operation",
    [
        AmdElementwiseOperation.ADD,
        AmdElementwiseOperation.MUL,
        AmdElementwiseOperation.RELU,
        AmdElementwiseOperation.THRESHOLD_BACKWARD,
    ],
)
def test_elementwise_operations_and_exact_aliasing(  # noqa: PLR0915 - full dispatch contract
    operation: AmdElementwiseOperation, *, in_place: bool
) -> None:
    harness = _harness()
    count = 65
    input_a = tuple(float((i % 17) - 8) for i in range(count))
    input_b = tuple(float((i % 5) - 2) for i in range(count))
    input_a_va = AMD_QUEUE_VIRTUAL_ADDRESS - 3 * PAGE_TABLE_SIZE
    input_b_va = AMD_QUEUE_VIRTUAL_ADDRESS - 2 * PAGE_TABLE_SIZE
    output_va = AMD_QUEUE_VIRTUAL_ADDRESS - PAGE_TABLE_SIZE
    a_physical = SCRATCH_PHYSICAL_BASE + 20 * PAGE_TABLE_SIZE
    b_physical = SCRATCH_PHYSICAL_BASE + 21 * PAGE_TABLE_SIZE
    output_physical = SCRATCH_PHYSICAL_BASE + 22 * PAGE_TABLE_SIZE
    harness.fake.a_address = _BAR0_BASE + a_physical
    harness.fake.b_address = _BAR0_BASE + b_physical
    harness.fake.output_address = _BAR0_BASE + output_physical
    harness.fake.operation = operation
    harness.fake.element_count = count
    harness.fake.store(harness.fake.a_address, struct.pack(f"<{count}f", *input_a))
    harness.fake.store(harness.fake.b_address, struct.pack(f"<{count}f", *input_b))

    effective_b_va: int | None = input_b_va
    if operation is AmdElementwiseOperation.RELU:
        effective_b_va = None
        harness.fake.b_address = harness.fake.a_address
        expected = tuple(max(a, 0.0) for a in input_a)
    elif operation is AmdElementwiseOperation.ADD:
        expected = tuple(a + b for a, b in zip(input_a, input_b, strict=True))
    elif operation is AmdElementwiseOperation.THRESHOLD_BACKWARD:
        expected = tuple(a if b > 0.0 else 0.0 for a, b in zip(input_a, input_b, strict=True))
    else:
        expected = tuple(a * b for a, b in zip(input_a, input_b, strict=True))
    if in_place:
        if operation is AmdElementwiseOperation.MUL:
            output_va = input_b_va
            harness.fake.output_address = harness.fake.b_address
        else:
            output_va = input_a_va
            harness.fake.output_address = harness.fake.a_address
    harness.fake.store(harness.fake.output_address + count * 4, bytes([0xA5]) * 16)

    result = harness.controller.execute_elementwise(
        _kernel(),
        operation,
        input_a_va,
        effective_b_va,
        output_va,
        count,
        completion_value=_COMPLETION_VALUE,
    )

    actual = struct.unpack(f"<{count}f", harness.fake.load(harness.fake.output_address, count * 4))
    assert actual == expected
    assert harness.fake.load(harness.fake.output_address + count * 4, 16) == bytes([0xA5]) * 16
    assert result.operation is operation
    assert result.element_count == count
    assert result.dispatch.global_size == (128, 1, 1)
    assert result.dispatch.local_size == (64, 1, 1)
    assert result.wptr == len(encode_dispatch(result.dispatch))
    assert result.remaining_table_physical_addresses == (_ROOT,)
    kernarg_physical = SCRATCH_PHYSICAL_BASE + 6 * PAGE_TABLE_SIZE
    kernargs = struct.pack(
        "<QQQIfQQ",
        input_a_va,
        input_b_va if effective_b_va is not None else input_a_va,
        output_va,
        count,
        1.0,
        0,
        0,
    ).ljust(_KERNARG_SIZE, b"\0")
    assert _write(_BAR0_BASE + kernarg_physical, kernargs) in harness.fake.events
    external_addresses = {
        _BAR0_BASE + a_physical,
        _BAR0_BASE + b_physical,
        _BAR0_BASE + output_physical,
    }
    assert not any(
        kind == "write" and address in external_addresses
        for kind, address, _ in harness.fake.events
    )
    assert harness.flushes == ["gc", "mm"] * 7
    _assert_released(harness)


@pytest.mark.parametrize(
    ("operation", "code"),
    [
        (AmdElementwiseOperation.ADD, 0),
        (AmdElementwiseOperation.MUL, 1),
        (AmdElementwiseOperation.RELU, 2),
        (AmdElementwiseOperation.THRESHOLD_BACKWARD, 3),
        (AmdElementwiseOperation.SUM, 4),
        (AmdElementwiseOperation.SCALAR_MUL, 5),
    ],
)
def test_elementwise_source_selects_operation_at_compile_time(
    operation: AmdElementwiseOperation, code: int
) -> None:
    source = _elementwise_kernel_source(operation)

    assert source.startswith(
        f"#define AMD_ELEMENTWISE_TYPE float\n#define AMD_ELEMENTWISE_OPERATION {code}\n"
    )
    assert "if (i < n)" in source
    assert "c[i] = a[i] + alpha * b[i];" in source
    assert "c[i] = a[i] * b[i];" in source
    assert "c[i] = !(a[i] < 0.0f) ? a[i] : 0.0f;" in source
    assert "c[i] = !(b[i] <= 0.0f) ? a[i] : 0.0f;" in source
    assert "for (unsigned int j = 0; j < n; ++j) total += a[j];" in source
    assert "c[i] = a[i] * b[0];" in source
    fp16_source = _elementwise_kernel_source(
        AmdElementwiseOperation.ADD, dtype=AmdElementwiseDType.FP16
    )
    assert fp16_source.startswith("#define AMD_ELEMENTWISE_TYPE __fp16\n")
    with pytest.raises(ValueError, match="FP16 is not supported"):
        _elementwise_kernel_source(AmdElementwiseOperation.SUM, dtype=AmdElementwiseDType.FP16)


def test_matmul_spec_defines_strided_ranges_and_kernel_constants() -> None:
    spec = AmdMatmulSpec(3, 4, 2, 4, 1, 1, 4)
    spec.validate()
    assert spec.output_element_count == spec.m * spec.n
    assert spec.input_a_element_count == spec.m * spec.k
    assert spec.input_b_element_count == spec.k * spec.n

    source = _elementwise_kernel_source(AmdElementwiseOperation.MATMUL, spec)
    assert "#define AMD_MATMUL_K 4U" in source
    assert "#define AMD_MATMUL_N 2U" in source
    assert "#define AMD_MATMUL_B_STRIDE0 1U" in source
    assert "#define AMD_MATMUL_B_STRIDE1 4U" in source
    row_source = _elementwise_kernel_source(AmdElementwiseOperation.ROW_ADD, spec)
    assert "#define AMD_ELEMENTWISE_OPERATION 7\n" in row_source
    assert "c[i] = a[i] + alpha * b[i % AMD_MATMUL_N];" in row_source
    column_source = _elementwise_kernel_source(AmdElementwiseOperation.COLUMN_SUM, spec)
    assert "#define AMD_ELEMENTWISE_OPERATION 8\n" in column_source
    assert "#define AMD_MATMUL_M 3U" in column_source
    assert "j < AMD_MATMUL_M" in column_source
    with pytest.raises(ValueError, match="requires a matmul_spec"):
        _elementwise_kernel_source(AmdElementwiseOperation.MATMUL)
    with pytest.raises(ValueError, match="positive u32"):
        replace(spec, k=0).validate()


def test_elementwise_kernel_cache_includes_operation_arch_and_comgr_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compile_calls: list[tuple[str, str]] = []

    def fake_compile(source: str, arch: str) -> bytes:
        compile_calls.append((source, arch))
        return b"kernel"

    monkeypatch.setattr(amd_vector_module, "compile_hip", fake_compile)
    monkeypatch.setattr(amd_vector_module, "load_hsaco", lambda _blob: _kernel())
    monkeypatch.setattr(amd_vector_module, "comgr_version", lambda: (3, 0))
    amd_vector_module._compile_elementwise_kernel.cache_clear()
    try:
        first = amd_vector_module._elementwise_kernel(AmdElementwiseOperation.ADD, "gfx1200")
        repeated = amd_vector_module._elementwise_kernel(AmdElementwiseOperation.ADD, "gfx1200")
        other = amd_vector_module._elementwise_kernel(AmdElementwiseOperation.MUL, "gfx1200")
        assert first is repeated
        assert first is not other
        assert len(compile_calls) == len([first, other])

        monkeypatch.setattr(amd_vector_module, "comgr_version", lambda: (3, 1))
        recompiled = amd_vector_module._elementwise_kernel(AmdElementwiseOperation.ADD, "gfx1200")
        assert len(compile_calls) == len([first, other, recompiled])
        assert {arch for _source, arch in compile_calls} == {"gfx1200"}
    finally:
        amd_vector_module._compile_elementwise_kernel.cache_clear()


@pytest.mark.parametrize(
    ("operation", "input_a_va", "input_b_va", "output_va", "element_count", "match"),
    [
        ("add", 0x700000001000, 0x700000002000, 0x700000003000, 65, "operation"),
        (AmdElementwiseOperation.ADD, 0x700000001000, None, 0x700000003000, 65, "required"),
        (AmdElementwiseOperation.MUL, 0x700000001000, None, 0x700000003000, 65, "required"),
        (
            AmdElementwiseOperation.RELU,
            0x700000001000,
            0x700000002000,
            0x700000003000,
            65,
            "must be None",
        ),
        (AmdElementwiseOperation.ADD, 0x700000001000, 0x700000002000, 0x700000003000, 0, "u32"),
        (AmdElementwiseOperation.ADD, 0x700000001000, 0x700000002000, 0x700000003000, -1, "u32"),
        (
            AmdElementwiseOperation.ADD,
            0x700000001000,
            0x700000002000,
            0x700000003000,
            0xFFFFFFFF,
            "64-thread dispatch rounding",
        ),
        (
            AmdElementwiseOperation.ADD,
            0x700000001000,
            0x700000002000,
            0x700000003000,
            1 << 32,
            "u32",
        ),
        (
            AmdElementwiseOperation.ADD,
            0x700000001000,
            0x700000002000,
            0x700000003000,
            True,
            "u32",
        ),
        (AmdElementwiseOperation.ADD, 0, 0x700000002000, 0x700000003000, 65, "input_a_va"),
        (
            AmdElementwiseOperation.ADD,
            0x700000001002,
            0x700000002000,
            0x700000003000,
            65,
            "aligned",
        ),
        (
            AmdElementwiseOperation.ADD,
            0x700000001000,
            0x700000002000,
            0x700000001004,
            65,
            "partially overlap",
        ),
        (
            AmdElementwiseOperation.ADD,
            0x700000001000,
            0x700000002000,
            0x700000002004,
            65,
            "partially overlap",
        ),
        (
            AmdElementwiseOperation.RELU,
            (1 << 48) - 4,
            None,
            0x700000003000,
            2,
            "exceeds",
        ),
    ],
)
def test_elementwise_validation_has_no_device_side_effects(  # noqa: PLR0913, PLR0917
    operation: object,
    input_a_va: object,
    input_b_va: object,
    output_va: object,
    element_count: object,
    match: str,
) -> None:
    harness = _harness()

    with pytest.raises((TypeError, ValueError), match=match):
        harness.controller.execute_elementwise(
            _kernel(),
            cast("AmdElementwiseOperation", operation),
            cast("int", input_a_va),
            cast("int | None", input_b_va),
            cast("int", output_va),
            cast("int", element_count),
        )

    assert harness.fake.events == []
    assert harness.flushes == []
    _assert_released(harness)


def test_public_elementwise_validation_precedes_device_access() -> None:
    with pytest.raises(ValueError, match="element_count"):
        run_amd_elementwise(
            StubPciTransport(),
            cast("AmdDiscovery", object()),
            AmdElementwiseOperation.RELU,
            0x700000001000,
            None,
            0x700000001000,
            0,
        )
    with pytest.raises(AmdQueueStateError, match="owned allocator and carve_out"):
        run_amd_elementwise(
            StubPciTransport(),
            cast("AmdDiscovery", object()),
            AmdElementwiseOperation.RELU,
            0x700000001000,
            None,
            0x700000001000,
            1,
        )


def test_random_source_uses_dispatch_arguments_instead_of_recompilation() -> None:
    source = _elementwise_kernel_source(AmdElementwiseOperation.RANDOM_UNIFORM)
    normal_source = _elementwise_kernel_source(AmdElementwiseOperation.RANDOM_NORMAL)

    assert "__builtin_amdgcn_workgroup_size_x" not in source
    assert "unsigned long long random_seed, unsigned long long random_offset" in source
    assert "random_seed + random_offset + i" in source
    assert "random_seed + random_offset + 2ULL * i" in normal_source
    assert "AMD_RANDOM_SEED" not in source
    assert "AMD_RANDOM_OFFSET" not in normal_source
    assert "(z >> 40) * 0x1.0p-24f" in source
    assert "1.0f - (z1 >> 40) * 0x1.0p-24f" in normal_source


def test_random_dispatch_packs_seed_and_offset_without_an_input_allocation() -> None:
    harness = _harness()
    count = 65
    output_va = AMD_QUEUE_VIRTUAL_ADDRESS - PAGE_TABLE_SIZE
    output_physical = SCRATCH_PHYSICAL_BASE + 22 * PAGE_TABLE_SIZE
    harness.fake.a_address = _BAR0_BASE + output_physical
    harness.fake.b_address = _BAR0_BASE + output_physical
    harness.fake.output_address = _BAR0_BASE + output_physical
    harness.fake.operation = AmdElementwiseOperation.RANDOM_UNIFORM
    harness.fake.element_count = count
    spec = AmdRandomSpec(seed=0xFEDCBA9876543210, offset=7)

    result = harness.controller.execute_elementwise(
        _kernel(),
        AmdElementwiseOperation.RANDOM_UNIFORM,
        output_va,
        None,
        output_va,
        count,
        random_spec=spec,
        completion_value=_COMPLETION_VALUE,
    )

    assert result.operation is AmdElementwiseOperation.RANDOM_UNIFORM
    assert result.element_count == count
    assert result.dispatch.global_size == (128, 1, 1)
    kernarg_physical = SCRATCH_PHYSICAL_BASE + 6 * PAGE_TABLE_SIZE
    kernargs = struct.pack(
        "<QQQIfQQ", output_va, output_va, output_va, count, 1.0, spec.seed, spec.offset
    ).ljust(_KERNARG_SIZE, b"\0")
    assert _write(_BAR0_BASE + kernarg_physical, kernargs) in harness.fake.events
    assert not any(
        kind == "write" and address == _BAR0_BASE + output_physical
        for kind, address, _ in harness.fake.events
    )
    _assert_released(harness)


def test_random_validation_rejects_missing_or_invalid_generator_state() -> None:
    harness = _harness()
    va = AMD_QUEUE_VIRTUAL_ADDRESS - PAGE_TABLE_SIZE
    spec = AmdRandomSpec(seed=1, offset=2)
    for operation in (
        AmdElementwiseOperation.RANDOM_UNIFORM,
        AmdElementwiseOperation.RANDOM_NORMAL,
    ):
        with pytest.raises(TypeError, match="requires an AmdRandomSpec"):
            harness.controller.execute_elementwise(_kernel(), operation, va, None, va, 1)
        with pytest.raises(ValueError, match="dummy input address"):
            harness.controller.execute_elementwise(
                _kernel(), operation, va - PAGE_TABLE_SIZE, None, va, 1, random_spec=spec
            )
    with pytest.raises(ValueError, match="random_spec is not valid"):
        harness.controller.execute_elementwise(
            _kernel(), AmdElementwiseOperation.ADD, va, va, va, 1, random_spec=spec
        )
    with pytest.raises(ValueError, match="must be u64"):
        harness.controller.execute_elementwise(
            _kernel(),
            AmdElementwiseOperation.RANDOM_UNIFORM,
            va,
            None,
            va,
            1,
            random_spec=AmdRandomSpec(seed=-1, offset=0),
        )
    assert harness.fake.events == []
    assert harness.flushes == []
    _assert_released(harness)


def test_relu_and_threshold_backward_nan_and_neg_zero_semantics() -> None:
    relu_f16 = _elementwise_kernel_source(
        AmdElementwiseOperation.RELU, dtype=AmdElementwiseDType.FP16
    )
    assert "!((float)a[i] < 0.0f) ? a[i] : (__fp16)0.0f;" in relu_f16
    assert "amdgpu_flat_work_group_size(64, 64)" in relu_f16

    xs = [-1.0, -0.0, 0.0, 2.5, float("nan")]
    cpu_relu = torch.relu(torch.tensor(xs, dtype=torch.float32))
    for x, want in zip(xs, cpu_relu.tolist(), strict=True):
        got = x if not (x < 0.0) else 0.0
        if math.isnan(want):
            assert math.isnan(got)
        else:
            assert struct.pack("<f", got) == struct.pack("<f", want)

    grads = [5.0, 5.0, 5.0, 5.0, float("nan")]
    selfs = [-1.0, 0.0, 1.0, float("nan"), -1.0]
    cpu_tb = torch.ops.aten.threshold_backward(
        torch.tensor(grads, dtype=torch.float32),
        torch.tensor(selfs, dtype=torch.float32),
        0,
    )
    for g_val, s_val, want in zip(grads, selfs, cpu_tb.tolist(), strict=True):
        got = g_val if not (s_val <= 0.0) else 0.0
        if math.isnan(want):
            assert math.isnan(got)
        else:
            assert got == want


def test_max_pool_nan_inf_and_offset_flt_max_semantics() -> None:
    conv = AmdConvSpec(1, 1, 1, 2, 2, 1, 2, 1, 2, 0, 0)
    mp_src = _elementwise_kernel_source(AmdElementwiseOperation.MAX_POOL, conv_spec=conv)
    mpi_src = _elementwise_kernel_source(
        AmdElementwiseOperation.MAX_POOL_WITH_INDICES, conv_spec=conv
    )
    for src in (mp_src, mpi_src):
        assert "float best = -__builtin_inff();" in src
        assert "bool has_best = false;" in src
        assert "if (!has_best || value > best || (value != value && best == best))" in src
    assert "void* b_raw" in mpi_src
    assert "void* b = b_raw;" in mpi_src
    assert "((long long*)b)[i] = best_index;" in mpi_src

    width = 2
    row1_offset = 1 * width
    flt_min_neg = -3.4028234663852886e38
    for row1 in (
        [-math.inf, -math.inf],
        [flt_min_neg, flt_min_neg],
        [-1.0, math.nan],
        [math.nan, 5.0],
    ):
        plane = torch.tensor([[[[100.0, 100.0], row1]]], dtype=torch.float32)
        cpu_out, cpu_idx = F.max_pool2d(
            plane, kernel_size=(1, width), stride=(1, width), return_indices=True
        )
        best = -math.inf
        best_index = 0
        has_best = False
        for kx, value in enumerate(row1):
            if (not has_best) or (value > best) or (math.isnan(value) and not math.isnan(best)):
                best = value
                best_index = row1_offset + kx
                has_best = True
        want_val = float(cpu_out[0, 0, 1, 0].item())
        want_idx = int(cpu_idx[0, 0, 1, 0].item())
        assert best_index == want_idx
        if math.isnan(want_val):
            assert math.isnan(best)
        else:
            assert best == want_val

    best = -math.inf
    best_index = 0
    has_best = False
    for kx, value in enumerate([math.nan, math.nan]):
        if (not has_best) or (value > best) or (math.isnan(value) and not math.isnan(best)):
            best = value
            best_index = row1_offset + kx
            has_best = True
    assert math.isnan(best)
    assert best_index == row1_offset
