import struct
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest
from typing_extensions import override

from chestnut_runtime import (
    AMD_QUEUE_VIRTUAL_ADDRESS,
    GC_HW_ID,
    NBIF_HW_ID,
    AmdKernelImage,
    AmdQueueStateError,
    AmdWmmaController,
    BlockState,
    DispatchSpec,
    FakePageTableMemory,
    IpInstance,
    IpVersion,
    MmioRegion,
    PciBarInfo,
    TLSFAllocator,
    VmLevel,
    encode_leaf_entry,
    page_index,
    plan_amd_scratch_carve_out,
)
from chestnut_runtime.amd_page_tables import PAGE_TABLE_ENTRIES, PAGE_TABLE_SIZE
from chestnut_runtime.amd_pm4 import (
    encode_acquire_mem,
    encode_dispatch_direct,
    encode_gpu_timestamp,
    encode_program_state,
    encode_release_mem,
    encode_thread_dimensions,
    encode_timed_dispatch,
)
from chestnut_runtime.amd_wmma import _minimum_scratch_size, wmma_kernel_source
from tests.unit.runtime import StubPciTransport

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from chestnut_pci.usb_session import ReadableBuffer

_BAR0_BASE = 0x1_0000_0000
_BAR2_BASE = 0x2_0000_0000
_BAR5_BASE = 0x3_0000_0000
_VRAM_SIZE = 128 << 20
_GC_BASE0 = 0x0003_0000
_GC_BASE1 = 0x0004_0000
_NBIF_BASE2 = 0x0008_0000
_HDP_TARGET = 0x0009_0000
_ROOT = 0x1000
_N = 128
_MATRIX_BYTES = _N * _N * 2
_LARGE_PAGE_SIZE = 1 << 21
_PHYSICAL_ADDRESS_MASK = 0x0000FFFFFFFFF000
_COMPLETION_VALUE = 0x1234ABCD
_ACTIVE_OFFSET = 0x1FAB
_DEQUEUE_OFFSET = 0x1FC1
_HDP_REMAP_OFFSET = 301
_DOORBELL_OFFSET = 24
_ENTRY_POINT = 0x100
_KERNARG_SIZE = 64
_IMAGE = bytes(range(256)) * 2
_DISPATCH_DWORDS = 70
_DISPATCH_COUNT = 3
_MAX_RELATIVE_ERROR = 1e-2
_BEST_MICROSECONDS = 4


def _u32(value: int) -> bytes:
    return value.to_bytes(4, "little")


def _offset(base: int, register: int) -> int:
    return (base + register) * 4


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
        group_segment_size=36864,
        kernarg_segment_size=_KERNARG_SIZE,
        enable_dispatch_ptr=0,
        enable_private_segment_sgpr=0,
    )
    return replace(kernel, **changes)


def _inputs() -> tuple[bytes, bytes, bytes, np.ndarray]:
    generator = np.random.default_rng(0xC0FFEE)
    a = generator.standard_normal((_N, _N), dtype=np.float32).astype(np.float16)
    b = generator.standard_normal((_N, _N), dtype=np.float32).astype(np.float16)
    bt = np.ascontiguousarray(b.T)
    c = np.zeros((_N, _N), dtype=np.float16)
    expected = (a.astype(np.float32) @ b.astype(np.float32)).astype(np.float16)
    return a.tobytes(), bt.tobytes(), c.tobytes(), expected


class _FakeSession(StubPciTransport):
    def __init__(self, completion_value: int) -> None:
        self._bytes: dict[int, int] = {}
        self.writes: list[tuple[int, bytes]] = []
        self.completion_value = completion_value
        self.completion_address = 0
        self.timing_address = 0
        self.a_address = 0
        self.bt_address = 0
        self.c_address = 0
        self.dispatch_index = 0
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
        index = self.dispatch_index
        a = np.frombuffer(self.load(self.a_address, _MATRIX_BYTES), dtype=np.float16).reshape(
            _N, _N
        )
        bt = np.frombuffer(self.load(self.bt_address, _MATRIX_BYTES), dtype=np.float16).reshape(
            _N, _N
        )
        output = (a.astype(np.float32) @ bt.T.astype(np.float32)).astype(np.float16)
        self.store(self.c_address, output.tobytes())
        start = 1_000 + index * 1_000
        end = start + 500 - index * 50
        self.store(self.timing_address + index * 16, struct.pack("<QQ", start, end))
        self.store(self.completion_address, _u32(self.completion_value + index))
        self.dispatch_index += 1

    @override
    def pcie_mem_read(self, address: int, size: int) -> bytes:
        return self.load(address, size)

    @override
    def pcie_mem_write(self, address: int, data: "ReadableBuffer") -> None:
        raw = self._to_bytes(data)
        self.writes.append((address, raw))
        self.store(address, raw)
        if address == self.doorbell_address:
            self._execute()
        if address == self.dequeue_address:
            self.store(self.active_address, _u32(0))


class _RecordingPageTableMemory:
    def __init__(self) -> None:
        self._memory = FakePageTableMemory()
        self.entry_writes: list[tuple[int, int, int]] = []

    def read_entry(self, table_physical_address: int, index: int) -> int:
        return self._memory.read_entry(table_physical_address, index)

    def write_entry(self, table_physical_address: int, index: int, value: int) -> None:
        self.entry_writes.append((table_physical_address, index, value))
        self._memory.write_entry(table_physical_address, index, value)

    def write_entries(
        self,
        table_physical_address: int,
        start_index: int,
        values: "Sequence[int]",
    ) -> None:
        entries = tuple(values)
        self._memory.write_entries(table_physical_address, start_index, entries)
        for offset, value in enumerate(entries):
            self.entry_writes.append((table_physical_address, start_index + offset, value))

    def zero_table(self, table_physical_address: int) -> None:
        self._memory.zero_table(table_physical_address)

    def read_table(self, table_physical_address: int) -> tuple[int, ...]:
        return self._memory.read_table(table_physical_address)


@dataclass(slots=True)
class _Harness:
    controller: AmdWmmaController
    fake: _FakeSession
    memory: _RecordingPageTableMemory
    allocator: TLSFAllocator
    flushes: list[str]
    physical_base: int


def _harness() -> _Harness:
    memory = _RecordingPageTableMemory()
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
    fake = _FakeSession(_COMPLETION_VALUE)
    physical_base = selected.physical_address
    fake.completion_address = _BAR0_BASE + physical_base + 4 * PAGE_TABLE_SIZE
    image_physical = (
        physical_base + 5 * PAGE_TABLE_SIZE + _LARGE_PAGE_SIZE - 1
    ) & -_LARGE_PAGE_SIZE
    fake.a_address = _BAR0_BASE + image_physical + _LARGE_PAGE_SIZE
    fake.bt_address = fake.a_address + _LARGE_PAGE_SIZE
    fake.c_address = fake.bt_address + _LARGE_PAGE_SIZE
    fake.timing_address = _BAR0_BASE + physical_base + 6 * PAGE_TABLE_SIZE
    bars = (
        PciBarInfo(0, _BAR0_BASE, _VRAM_SIZE, prefetch=True, is_64bit=True),
        PciBarInfo(2, _BAR2_BASE, PAGE_TABLE_SIZE, prefetch=False, is_64bit=False),
        PciBarInfo(5, _BAR5_BASE, 64 << 20, prefetch=False, is_64bit=False),
    )
    vram, doorbell, mmio = (MmioRegion(bar=bar, session=fake) for bar in bars)
    flushes: list[str] = []
    controller = AmdWmmaController(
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
    return _Harness(controller, fake, memory, allocator, flushes, physical_base)


def _root_snapshot(memory: _RecordingPageTableMemory) -> tuple[int, ...]:
    return tuple(memory.read_entry(_ROOT, index) for index in range(PAGE_TABLE_ENTRIES))


def _assert_released(harness: _Harness) -> None:
    assert _root_snapshot(harness.memory) == (0,) * PAGE_TABLE_ENTRIES
    assert all(block.state is BlockState.FREE for block in harness.allocator.blocks)


def _assert_leaf_mapping(  # noqa: PLR0913 - mapping and encoding controls are independent
    memory: _RecordingPageTableMemory,
    virtual_address: int,
    physical_address: int,
    level: VmLevel,
    *,
    uncached: bool,
    fragment: int = 0,
) -> None:
    table_address = _ROOT
    for current_level in (VmLevel.ROOT, VmLevel.PDB1, VmLevel.PDB0, VmLevel.PTB):
        index = page_index(virtual_address, current_level)
        value = next(
            (
                written
                for table, entry_index, written in memory.entry_writes
                if table == table_address and entry_index == index and written
            ),
            None,
        )
        assert value is not None
        if current_level is level:
            assert value == encode_leaf_entry(
                physical_address, level, uncached=uncached, fragment=fragment
            )
            return
        assert not value & (1 << 63)
        table_address = value & _PHYSICAL_ADDRESS_MASK


def test_gpu_timestamp_exact_packet_and_dispatch_order() -> None:
    start_address = 0x23456789AB00
    end_address = 0x23456789AB08
    assert encode_gpu_timestamp(start_address) == (
        0xC0064900,
        0x00000514,
        0x60000000,
        0x6789AB00,
        0x2345,
        0,
        0,
        0,
    )
    spec = DispatchSpec(
        program_base=0x12345678000,
        entry_point=_ENTRY_POINT,
        kernarg_address=0x23456789A000,
        completion_address=0x3456789ABC00,
        rsrc1=0x00110022,
        rsrc2=0x00330084,
        rsrc3=0x00550066,
        global_size=(128, 1, 1),
        local_size=(128, 1, 1),
        wave32=True,
        completion_value=_COMPLETION_VALUE,
    )
    assert encode_timed_dispatch(
        spec,
        start_address=start_address,
        end_address=end_address,
    ) == (
        *encode_acquire_mem(),
        *encode_program_state(spec),
        *encode_thread_dimensions(spec),
        *encode_gpu_timestamp(start_address),
        *encode_dispatch_direct(spec),
        *encode_gpu_timestamp(end_address),
        *encode_release_mem(spec),
    )


def test_kernel_source_uses_reference_lds_geometry() -> None:
    source = wmma_kernel_source(_N)
    for definition in (
        "#define BM 128",
        "#define BN 128",
        "#define BK 16",
        "#define TM 4",
        "#define TN 4",
        "#define LBK 64",
        "#define LDS_STRIDE 72",
        "#define THREADS 128",
        f"#define NN {_N}",
    ):
        assert definition in source
    assert "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12" in source
    assert "__builtin_amdgcn_workgroup_size" not in source


def test_minimum_scratch_size_covers_allocations_tables_and_alignment() -> None:
    assert _minimum_scratch_size(_kernel(), _N) == 5 * _LARGE_PAGE_SIZE + 10 * PAGE_TABLE_SIZE
    assert _minimum_scratch_size(_kernel(), 4096) == 50 * _LARGE_PAGE_SIZE + 10 * PAGE_TABLE_SIZE


def test_wmma_upload_grid_kernargs_timings_and_cleanup() -> None:
    harness = _harness()
    input_a, input_bt, input_c, expected = _inputs()

    result = harness.controller.execute(
        _kernel(),
        input_a,
        input_bt,
        input_c,
        n=_N,
        timeout=0.5,
        completion_value=_COMPLETION_VALUE,
        warmups=1,
        iterations=2,
    )

    assert result.dispatch.workgroup_counts == (1, 1, 1)
    assert result.dispatch.global_size == (128, 1, 1)
    assert result.dispatch.local_size == (128, 1, 1)
    assert result.wptr == _DISPATCH_COUNT * _DISPATCH_DWORDS
    assert harness.fake.dispatch_index == _DISPATCH_COUNT
    image_virtual = (
        AMD_QUEUE_VIRTUAL_ADDRESS + 4 * PAGE_TABLE_SIZE + _LARGE_PAGE_SIZE - 1
    ) & -_LARGE_PAGE_SIZE
    a_virtual = image_virtual + _LARGE_PAGE_SIZE
    bt_virtual = a_virtual + _LARGE_PAGE_SIZE
    c_virtual = bt_virtual + _LARGE_PAGE_SIZE
    kernarg_virtual = c_virtual + _LARGE_PAGE_SIZE
    timing_virtual = kernarg_virtual + PAGE_TABLE_SIZE
    image_physical = (
        harness.physical_base + 5 * PAGE_TABLE_SIZE + _LARGE_PAGE_SIZE - 1
    ) & -_LARGE_PAGE_SIZE
    a_physical = image_physical + _LARGE_PAGE_SIZE
    bt_physical = a_physical + _LARGE_PAGE_SIZE
    c_physical = bt_physical + _LARGE_PAGE_SIZE
    kernarg_physical = harness.physical_base + 5 * PAGE_TABLE_SIZE
    timing_physical = kernarg_physical + PAGE_TABLE_SIZE
    for virtual_address, physical_address in (
        (image_virtual, image_physical),
        (a_virtual, a_physical),
        (bt_virtual, bt_physical),
        (c_virtual, c_physical),
    ):
        _assert_leaf_mapping(
            harness.memory,
            virtual_address,
            physical_address,
            VmLevel.PDB0,
            uncached=False,
            fragment=9,
        )
    for virtual_address, physical_address in (
        (AMD_QUEUE_VIRTUAL_ADDRESS, harness.physical_base + PAGE_TABLE_SIZE),
        (
            AMD_QUEUE_VIRTUAL_ADDRESS + PAGE_TABLE_SIZE,
            harness.physical_base + 2 * PAGE_TABLE_SIZE,
        ),
        (
            AMD_QUEUE_VIRTUAL_ADDRESS + 2 * PAGE_TABLE_SIZE,
            harness.physical_base + 3 * PAGE_TABLE_SIZE,
        ),
        (
            AMD_QUEUE_VIRTUAL_ADDRESS + 3 * PAGE_TABLE_SIZE,
            harness.physical_base + 4 * PAGE_TABLE_SIZE,
        ),
        (kernarg_virtual, kernarg_physical),
        (timing_virtual, timing_physical),
    ):
        _assert_leaf_mapping(
            harness.memory,
            virtual_address,
            physical_address,
            VmLevel.PTB,
            uncached=True,
        )
    kernargs = harness.fake.load(_BAR0_BASE + kernarg_physical, _KERNARG_SIZE)
    assert kernargs == struct.pack("<QQQ", c_virtual, a_virtual, bt_virtual).ljust(
        _KERNARG_SIZE, b"\0"
    )
    assert kernargs[0x2C:] == bytes(_KERNARG_SIZE - 0x2C)
    output = np.asarray(result.output, dtype=np.float32).reshape(64, _N)
    error = np.abs(output - expected[:64].astype(np.float32)).max()
    relative_error = error / np.abs(expected[:64].astype(np.float32)).max()
    assert relative_error < _MAX_RELATIVE_ERROR
    assert len(result.warmup_timings) == 1
    assert [timing.elapsed_ticks for timing in result.timings] == [450, 400]
    assert result.best_timing.elapsed_microseconds == _BEST_MICROSECONDS
    assert result.best_tflops == pytest.approx(1.048576)
    assert result.remaining_table_physical_addresses == (_ROOT,)
    _assert_released(harness)


def test_invalid_kernel_has_no_device_side_effects() -> None:
    harness = _harness()
    input_a, input_bt, input_c, _ = _inputs()
    with pytest.raises(AmdQueueStateError, match="exactly 36864 bytes of LDS"):
        harness.controller.execute(
            _kernel(group_segment_size=0),
            input_a,
            input_bt,
            input_c,
            n=_N,
        )
    assert harness.fake.writes == []
    assert harness.flushes == []
    _assert_released(harness)


def test_run_amd_wmma_restores_the_clocks_it_pinned(monkeypatch: pytest.MonkeyPatch) -> None:
    import chestnut_runtime.amd_wmma as amd_wmma_module  # noqa: PLC0415
    from chestnut_runtime import AmdDiscovery, AmdGfxReadiness, BootState  # noqa: PLC0415
    from chestnut_runtime.amd_wmma import run_amd_wmma  # noqa: PLC0415

    calls: list[str] = []

    def record(name: str) -> "Callable[..., None]":
        def recorded(*_args: object, **_kwargs: object) -> None:
            calls.append(name)

        return recorded

    def failing_compile(*_args: object, **_kwargs: object) -> bytes:
        calls.append("compile")
        msg = "injected compile failure"
        raise RuntimeError(msg)

    state = SimpleNamespace(boot_state=BootState.AM_PARTIAL_BOOT_CANDIDATE)
    health = SimpleNamespace(reset_readiness=AmdGfxReadiness.READY)
    monkeypatch.setattr(amd_wmma_module, "_validated_instances", lambda _discovery: (None, None))
    monkeypatch.setattr(amd_wmma_module, "read_amd_state", lambda *_a, **_k: state)
    monkeypatch.setattr(amd_wmma_module, "read_amd_gfx", lambda *_a, **_k: health)
    monkeypatch.setattr(amd_wmma_module, "set_amd_high_performance", record("pin"))
    monkeypatch.setattr(amd_wmma_module, "restore_amd_default_clocks", record("restore"))
    monkeypatch.setattr(amd_wmma_module, "compile_hip", failing_compile)
    discovery = AmdDiscovery(
        vram_size=_VRAM_SIZE,
        discovery_offset=_VRAM_SIZE - (64 << 10),
        version=4,
        base64=True,
        instances=(),
        arch="gfx1200",
    )
    input_a, input_bt, input_c, _ = _inputs()
    with pytest.raises(RuntimeError, match="injected compile failure"):
        run_amd_wmma(StubPciTransport(), discovery, input_a, input_bt, input_c, n=_N, bars=())
    assert calls == ["pin", "compile", "restore"]
