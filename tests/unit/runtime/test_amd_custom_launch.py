import struct
from dataclasses import replace
from typing import cast

import pytest
from typing_extensions import override

import chestnut_runtime.memory_context as memory_context_module
from chestnut_runtime import (
    AMD_QUEUE_VIRTUAL_ADDRESS,
    GC_HW_ID,
    NBIF_HW_ID,
    AllocationNotFoundError,
    AmdCustomLaunchSpec,
    AmdDiscovery,
    AmdGfxHealth,
    AmdKernelImage,
    AmdQueueController,
    AmdQueueStateError,
    AmdStateSnapshot,
    CompileError,
    IpInstance,
    IpVersion,
    MemoryAccessBoundsError,
    MemoryContext,
    PciBarInfo,
    StreamGraphState,
    StreamOptions,
    Vmid0State,
    VmLevel,
    compile_hip,
    load_hsaco,
    page_index,
    validate_custom_launch_spec,
)
from chestnut_runtime.amd_compiler import (
    RSRC2_SCRATCH_EN,
    RSRC2_TRAP_PRESENT,
    KernelCodeProperties,
)
from chestnut_runtime.amd_custom import (
    AMD_CUSTOM_DEFAULT_LOCAL_THREADS,
    AMD_CUSTOM_LOCAL_THREAD_CHOICES,
    AMD_CUSTOM_MAX_GRID_X,
    AMD_CUSTOM_MAX_GRID_YZ,
    AMD_CUSTOM_MAX_IMAGE_BYTES,
    AMD_CUSTOM_MAX_KERNARG_BYTES,
    AMD_CUSTOM_MAX_LDS_BYTES,
    AMD_CUSTOM_MAX_LOCAL_THREADS,
    AMD_CUSTOM_WAVE32_THREADS,
    resolve_custom_launch_dimensions,
)
from chestnut_runtime.amd_page_tables import PAGE_TABLE_SIZE
from chestnut_runtime.amd_persistent_vector import AMD_PERSISTENT_VECTOR_RING_SIZE
from chestnut_runtime.stream_options import DEFAULT_STREAM_OPTIONS
from chestnut_runtime.stream_trace import launch_label
from tests.fakes.memory_context import FakeMemoryContext
from tests.unit.runtime import StubPciTransport

_ROOT = 0x1000
_VRAM_SIZE = 128 << 20
_BAR0_BASE = 0x1_0000_0000
_BAR2_BASE = 0x2_0000_0000
_BAR5_BASE = 0x3_0000_0000
_GC_BASE0 = 0x0003_0000
_GC_BASE1 = 0x0004_0000
_NBIF_BASE2 = 0x0008_0000
_HDP_TARGET = 0x0009_0000
_ACTIVE_OFFSET = 0x1FAB
_DEQUEUE_OFFSET = 0x1FC1
_HDP_REMAP_OFFSET = 301
_DOORBELL_OFFSET = 24
_PHYSICAL_ADDRESS_MASK = 0x0000FFFFFFFFF000
_LEAF_BIT = 1 << 63
_PACKET3_INDIRECT_BUFFER = 0x3F
_RING_DWORD_COUNT = AMD_PERSISTENT_VECTOR_RING_SIZE // 4
_COMPLETION_VA = AMD_QUEUE_VIRTUAL_ADDRESS + AMD_PERSISTENT_VECTOR_RING_SIZE + 2 * PAGE_TABLE_SIZE
_AM_BOOT_VERSION = 0xA000000D
_RLC_BOOTLOAD_COMPLETE = 1 << 31


def _kernel(**changes: object) -> AmdKernelImage:
    base = AmdKernelImage(
        image=b"\x01\x02\x03\x04" * 128,
        descriptor_offset=0x40,
        entry_point=0x100,
        rsrc1=0x00110022,
        rsrc2=0x00000084,
        rsrc3=0x00550066,
        wave32=True,
        private_segment_size=0,
        group_segment_size=0,
        kernarg_segment_size=24,
        enable_dispatch_ptr=0,
        enable_private_segment_sgpr=0,
        kernel_code_properties=(
            KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32
            | KernelCodeProperties.ENABLE_SGPR_KERNARG_SEGMENT_PTR
        ),
    )
    return replace(base, **changes)


def _spec(**changes: object) -> AmdCustomLaunchSpec:
    base = AmdCustomLaunchSpec(
        kernel=_kernel(),
        kernargs=struct.pack("<QQII", 0x7000_0000_0000, 0x7000_0000_1000, 256, 0),
        global_threads=256,
        local_threads=256,
        read_spans=((0x7000_0000_0000, 1024),),
        write_spans=((0x7000_0000_1000, 1024),),
        kernel_name="barbell_test_kernel",
        sizes=(256,),
    )
    return replace(base, **changes)


class _VmCompletingBarSession(StubPciTransport):
    def __init__(self) -> None:
        self.words: dict[int, int] = {}
        self.doorbell_wptrs: list[int] = []
        self.closed = False
        self.active_address = _BAR5_BASE + (_GC_BASE0 + _ACTIVE_OFFSET) * 4
        self.dequeue_address = _BAR5_BASE + (_GC_BASE0 + _DEQUEUE_OFFSET) * 4
        self.doorbell_address = _BAR2_BASE + _DOORBELL_OFFSET
        hdp_remap_address = _BAR5_BASE + (_NBIF_BASE2 + _HDP_REMAP_OFFSET) * 4
        self.words[hdp_remap_address] = _HDP_TARGET

    @override
    def pcie_mem_read(self, address: int, size: int) -> bytes:
        assert address % 4 == 0
        assert size % 4 == 0
        return b"".join(
            self.words.get(offset, 0).to_bytes(4, "little")
            for offset in range(address, address + size, 4)
        )

    @override
    def pcie_mem_write(self, address: int, data: bytes | bytearray | memoryview) -> None:
        raw = self._to_bytes(data)
        assert address % 4 == 0
        assert len(raw) % 4 == 0
        for offset in range(0, len(raw), 4):
            self.words[address + offset] = int.from_bytes(raw[offset : offset + 4], "little")
        if address == self.doorbell_address:
            wptr = int.from_bytes(raw, "little")
            self.doorbell_wptrs.append(wptr)
            self._complete_submission(wptr)
        elif address == self.dequeue_address:
            self.words[self.active_address] = 0

    @override
    def close(self) -> None:
        self.closed = True

    def _read_bar0_u64(self, physical_address: int) -> int:
        raw = self.pcie_mem_read(_BAR0_BASE + physical_address, 8)
        return int.from_bytes(raw, "little")

    def _read_bar0_u32(self, physical_address: int) -> int:
        return self.words.get(_BAR0_BASE + physical_address, 0)

    def _translate_va(self, virtual_address: int) -> int:
        table = _ROOT
        for level in (VmLevel.ROOT, VmLevel.PDB1, VmLevel.PDB0, VmLevel.PTB):
            entry = self._read_bar0_u64(table + page_index(virtual_address, level) * 8)
            assert entry & 1, f"unmapped VA 0x{virtual_address:X} at {level!r}"
            phys = entry & _PHYSICAL_ADDRESS_MASK
            if level is VmLevel.PTB or (entry & _LEAF_BIT):
                coverage_mask = (1 << 21) - 1 if level is VmLevel.PDB0 else PAGE_TABLE_SIZE - 1
                return phys + (virtual_address & coverage_mask)
            table = phys
        msg = f"failed to translate 0x{virtual_address:X}"
        raise AssertionError(msg)

    def _read_ring_dword(self, dword_index: int) -> int:
        byte_offset = (dword_index % _RING_DWORD_COUNT) * 4
        phys = self._translate_va(AMD_QUEUE_VIRTUAL_ADDRESS + byte_offset)
        return self._read_bar0_u32(phys)

    def _complete_submission(self, wptr: int) -> None:
        header = self._read_ring_dword(wptr - 4)
        if ((header >> 8) & 0xFF) == _PACKET3_INDIRECT_BUFFER:
            ib_lo = self._read_ring_dword(wptr - 3)
            ib_hi = self._read_ring_dword(wptr - 2)
            ib_va = ib_lo | (ib_hi << 32)
            ib_dwords = self._read_ring_dword(wptr - 1) & 0xFFFFF
            completion_word_va = ib_va + (ib_dwords - 3) * 4
            completion_value = self._read_bar0_u32(self._translate_va(completion_word_va))
        else:
            completion_value = self._read_ring_dword(wptr - 3)
        completion_phys = self._translate_va(_COMPLETION_VA)
        self.words[_BAR0_BASE + completion_phys] = completion_value


def _device_context(
    monkeypatch: pytest.MonkeyPatch,
    *,
    stream_options: StreamOptions | None = None,
) -> tuple[MemoryContext, _VmCompletingBarSession]:
    session = _VmCompletingBarSession()
    discovery = AmdDiscovery(
        vram_size=_VRAM_SIZE,
        discovery_offset=_VRAM_SIZE - (64 << 10),
        version=4,
        base64=True,
        instances=(
            IpInstance(
                die=0,
                hw_id=GC_HW_ID,
                instance=0,
                version=IpVersion(12, 0, 0),
                bases=(_GC_BASE0, _GC_BASE1),
            ),
            IpInstance(
                die=0,
                hw_id=NBIF_HW_ID,
                instance=0,
                version=IpVersion(6, 3, 1),
                bases=(0, 0, _NBIF_BASE2),
            ),
        ),
        arch="gfx1200",
    )
    vmid0 = Vmid0State(
        mm_start_pfn=0,
        mm_end_pfn=0,
        mm_base=_ROOT | 1,
        mm_cntl=0,
        gc_start_pfn=0,
        gc_end_pfn=0,
        gc_base=_ROOT | 1,
        gc_cntl=0,
    )
    amd_state = AmdStateSnapshot(
        scratch_reg5=0,
        scratch_reg6=0,
        scratch_reg7=_AM_BOOT_VERSION,
        grbm_status=0,
        cp_status=0,
        gc_protection_fault_status=0,
        mm_protection_fault_status=0,
        psp_sos_status=0,
        smu_message=0,
        smu_parameter=0,
        smu_response=1,
    )
    gfx_health = AmdGfxHealth(
        grbm_gfx_control=0,
        rlc_bootload_status=_RLC_BOOTLOAD_COMPLETE,
        cp_hqd_active=0,
        cp_mec_rs64_control=0,
        grbm_status=0,
        cp_status=0,
        pfp_program_counter_start_lo=0,
        pfp_program_counter_start_hi=0,
        me_program_counter_start_lo=0,
        me_program_counter_start_hi=0,
        mec_program_counter_start_lo=0,
        mec_program_counter_start_hi=0,
    )
    monkeypatch.setattr(memory_context_module, "read_vmid0_state", lambda *_a, **_k: vmid0)
    monkeypatch.setattr(memory_context_module, "flush_mm_tlb", lambda *_a, **_k: None)
    monkeypatch.setattr(memory_context_module, "read_amd_state", lambda *_a, **_k: amd_state)
    monkeypatch.setattr(memory_context_module, "read_amd_gfx", lambda *_a, **_k: gfx_health)
    monkeypatch.setattr(memory_context_module, "init_gc_hub", lambda *_a, **_k: None)
    monkeypatch.setattr(memory_context_module, "flush_gc_tlb", lambda *_a, **_k: None)
    monkeypatch.setattr(memory_context_module, "read_mc_base", lambda *_a, **_k: 0)
    bars = (
        PciBarInfo(0, _BAR0_BASE, _VRAM_SIZE, prefetch=True, is_64bit=True),
        PciBarInfo(2, _BAR2_BASE, PAGE_TABLE_SIZE, prefetch=False, is_64bit=False),
        PciBarInfo(5, _BAR5_BASE, 64 << 20, prefetch=False, is_64bit=False),
    )
    context = MemoryContext(
        session,
        discovery,
        bars=bars,
        stream_options=DEFAULT_STREAM_OPTIONS if stream_options is None else stream_options,
    )
    return context, session


def test_validate_custom_launch_spec_accepts_boundary_limits_and_exact_in_place() -> None:
    # Valid RDNA4 COMPUTE_PGM_RSRC2 with max granulated LDS (128 * 512B = 64 KiB),
    # TGID_X/Y/Z_EN (bits 7..9), TG_SIZE_EN (bit 10), TIDIG_COMP_CNT=2 (bits 12:11), USER_SGPR=2.
    valid_max_rsrc2 = (((AMD_CUSTOM_MAX_LDS_BYTES // 512) & 0x1FF) << 15) | 0x00001784
    max_kernel = _kernel(
        image=b"\x90\x00\x00\x00" * (AMD_CUSTOM_MAX_IMAGE_BYTES // 4),
        entry_point=AMD_CUSTOM_MAX_IMAGE_BYTES - 256,
        rsrc1=0,
        rsrc2=valid_max_rsrc2,
        rsrc3=0xFFFFFFFF,
        group_segment_size=AMD_CUSTOM_MAX_LDS_BYTES,
        kernarg_segment_size=AMD_CUSTOM_MAX_KERNARG_BYTES,
    )
    param_span = (0x7000_0000_0000, 1024)
    m_span = (0x7000_0000_1000, 1024)
    v_span = (0x7000_0000_2000, 1024)
    grad_span = (0x7000_0000_3000, 1024)
    spec = AmdCustomLaunchSpec(
        kernel=max_kernel,
        kernargs=b"\xaa" * AMD_CUSTOM_MAX_KERNARG_BYTES,
        global_threads=1024,
        local_threads=128,
        read_spans=(param_span, grad_span, m_span, v_span, grad_span),
        write_spans=(param_span, m_span, v_span),
        kernel_name="adamw_step_bf16",
        sizes=(256,),
    )

    spans = validate_custom_launch_spec(spec)
    assert spans == (param_span, m_span, v_span, grad_span)


@pytest.mark.parametrize("local_threads", list(range(32, 1025, 32)))
def test_validate_custom_launch_spec_accepts_all_wave32_workgroup_sizes(
    local_threads: int,
) -> None:
    assert AMD_CUSTOM_WAVE32_THREADS == 32
    assert AMD_CUSTOM_MAX_LOCAL_THREADS == 1024
    assert AMD_CUSTOM_DEFAULT_LOCAL_THREADS == 256
    expected_choices = frozenset(range(32, 1025, 32))
    assert expected_choices == AMD_CUSTOM_LOCAL_THREAD_CHOICES
    spec = _spec(local_threads=local_threads, global_threads=local_threads * 3)
    assert resolve_custom_launch_dimensions(spec) == (
        (local_threads * 3, 1, 1),
        (local_threads, 1, 1),
    )
    spans = validate_custom_launch_spec(spec)
    assert spans == ((0x7000_0000_1000, 1024), (0x7000_0000_0000, 1024))

    defaulted = _spec(local_threads=None, global_threads=512)
    assert resolve_custom_launch_dimensions(defaulted) == ((512, 1, 1), (256, 1, 1))
    assert validate_custom_launch_spec(defaulted) == spans


def test_validate_custom_launch_spec_rejects_bad_types() -> None:
    with pytest.raises(TypeError, match="AmdCustomLaunchSpec"):
        validate_custom_launch_spec(object())  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="AmdKernelImage"):
        validate_custom_launch_spec(_spec(kernel=object()))
    with pytest.raises(TypeError, match="bytes"):
        validate_custom_launch_spec(_spec(kernargs=bytearray(16)))
    with pytest.raises(TypeError, match="kernel_name"):
        validate_custom_launch_spec(_spec(kernel_name=123))
    with pytest.raises(ValueError, match="kernel_name"):
        validate_custom_launch_spec(_spec(kernel_name=""))
    with pytest.raises(ValueError, match="kernel_name"):
        validate_custom_launch_spec(_spec(kernel_name="   "))
    with pytest.raises(TypeError, match="sizes"):
        validate_custom_launch_spec(_spec(sizes=[16]))
    with pytest.raises(TypeError, match="sizes"):
        validate_custom_launch_spec(_spec(sizes=(True,)))
    with pytest.raises(ValueError, match="sizes"):
        validate_custom_launch_spec(_spec(sizes=(-1,)))
    with pytest.raises(TypeError, match="rsrc1"):
        validate_custom_launch_spec(_spec(kernel=_kernel(rsrc1=True)))
    with pytest.raises(TypeError, match="rsrc2"):
        validate_custom_launch_spec(_spec(kernel=_kernel(rsrc2="bad")))
    with pytest.raises(TypeError, match="rsrc3"):
        validate_custom_launch_spec(_spec(kernel=_kernel(rsrc3=None)))
    with pytest.raises(TypeError, match="kernel_code_properties"):
        validate_custom_launch_spec(_spec(kernel=_kernel(kernel_code_properties=True)))
    with pytest.raises(TypeError, match="allow_empty_spans"):
        validate_custom_launch_spec(_spec(allow_empty_spans="yes"))


@pytest.mark.parametrize(
    ("kernel_changes", "spec_changes", "match"),
    [
        ({"private_segment_size": 16}, {}, "scratch"),
        ({"enable_private_segment_sgpr": 1}, {}, "scratch"),
        ({"rsrc2": 0x00000084 | RSRC2_SCRATCH_EN}, {}, "SCRATCH_EN"),
        ({"rsrc2": 0xFFFFFFFF}, {}, "SCRATCH_EN"),
        ({"rsrc2": 0x00000084 | RSRC2_TRAP_PRESENT}, {}, "TRAP_PRESENT"),
        ({"rsrc2": 0x00000084 | (3 << 11)}, {}, "TIDIG_COMP_CNT=3"),
        ({"rsrc2": 0x00000080 | (3 << 1)}, {}, "USER_SGPR"),
        ({"rsrc2": 0x00000080 | (4 << 1)}, {}, "USER_SGPR"),
        ({"rsrc2": 0x00000080 | (1 << 1)}, {}, "USER_SGPR"),
        (
            {"kernel_code_properties": KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32},
            {},
            "ENABLE_SGPR_KERNARG_SEGMENT_PTR",
        ),
        (
            {
                "kernel_code_properties": (
                    KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32
                    | KernelCodeProperties.ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER
                )
            },
            {},
            "ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER",
        ),
        (
            {
                "kernel_code_properties": (
                    KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32
                    | KernelCodeProperties.ENABLE_SGPR_QUEUE_PTR
                )
            },
            {},
            "ENABLE_SGPR_QUEUE_PTR",
        ),
        (
            {
                "kernel_code_properties": (
                    KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32
                    | KernelCodeProperties.ENABLE_SGPR_DISPATCH_ID
                )
            },
            {},
            "ENABLE_SGPR_DISPATCH_ID",
        ),
        (
            {
                "kernel_code_properties": (
                    KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32
                    | KernelCodeProperties.ENABLE_SGPR_FLAT_SCRATCH_INIT
                )
            },
            {},
            "ENABLE_SGPR_FLAT_SCRATCH_INIT",
        ),
        (
            {
                "kernel_code_properties": (
                    KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32
                    | KernelCodeProperties.ENABLE_SGPR_PRIVATE_SEGMENT_SIZE
                )
            },
            {},
            "ENABLE_SGPR_PRIVATE_SEGMENT_SIZE",
        ),
        (
            {
                "kernel_code_properties": (
                    KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32
                    | KernelCodeProperties.USES_DYNAMIC_STACK
                )
            },
            {},
            "USES_DYNAMIC_STACK",
        ),
        (
            {"kernel_code_properties": KernelCodeProperties.ENABLE_SGPR_KERNARG_SEGMENT_PTR},
            {},
            "wave32",
        ),
        ({"kernel_code_properties": 0x1_0000}, {}, "kernel_code_properties"),
        ({"enable_dispatch_ptr": 1}, {}, "dispatch pointer"),
        ({"wave32": False}, {}, "wave32"),
        ({"image": b""}, {}, "nonempty"),
        ({"image": b"\x00" * 10}, {}, "4-byte aligned"),
        ({"image": b"\x00" * (AMD_CUSTOM_MAX_IMAGE_BYTES + 4)}, {}, "exceeds 131072"),
        ({"has_hidden_kernargs": True}, {}, "hidden kernargs"),
        ({"max_flat_workgroup_size": 0}, {}, "max_flat_workgroup_size"),
        ({"max_flat_workgroup_size": 1025}, {}, "max_flat_workgroup_size"),
        ({"entry_point": -4}, {}, "entry_point"),
        ({"entry_point": 4}, {}, "aligned to 256"),
        ({"entry_point": 512}, {}, "entry_point"),
        ({"rsrc1": -1}, {}, "rsrc1"),
        ({"rsrc1": 1 << 32}, {}, "rsrc1"),
        ({"rsrc2": -1}, {}, "rsrc2"),
        ({"rsrc2": 1 << 32}, {}, "rsrc2"),
        ({"rsrc3": -1}, {}, "rsrc3"),
        ({"rsrc3": 1 << 32}, {}, "rsrc3"),
        ({"kernarg_segment_size": -4}, {}, "kernarg_segment_size"),
        ({"kernarg_segment_size": 18}, {}, "4-byte aligned"),
        ({"kernarg_segment_size": AMD_CUSTOM_MAX_KERNARG_BYTES + 4}, {}, "exceeds 256"),
        ({}, {"kernargs": b"\x00" * (AMD_CUSTOM_MAX_KERNARG_BYTES + 1)}, "exceeds 256"),
        ({}, {"kernargs": b"\x00" * 20}, "must equal kernel.kernarg_segment_size"),
        ({}, {"kernargs": b""}, "must equal kernel.kernarg_segment_size"),
        ({}, {"kernargs": b"\x00" * 28}, "must equal kernel.kernarg_segment_size"),
        ({}, {"read_spans": (), "write_spans": ()}, "allow_empty_spans"),
        ({"group_segment_size": -1}, {}, "LDS"),
        ({"group_segment_size": AMD_CUSTOM_MAX_LDS_BYTES + 4}, {}, "LDS"),
    ],
)
def test_validate_custom_launch_spec_rejects_illegal_kernel_resources(
    kernel_changes: dict[str, object],
    spec_changes: dict[str, object],
    match: str,
) -> None:
    bad_spec = _spec(kernel=_kernel(**kernel_changes), **spec_changes)
    with pytest.raises(ValueError, match=match):
        validate_custom_launch_spec(bad_spec)


@pytest.mark.parametrize(
    ("global_threads", "local_threads", "exc_type"),
    [
        (256, 0, ValueError),
        (256, 16, ValueError),
        (256, 48, ValueError),
        (256, 112, ValueError),
        (2048, 2048, ValueError),
        (0, 256, ValueError),
        (-256, 256, ValueError),
        (300, 256, ValueError),
        (0x1_0000_0000, 256, ValueError),
        (256, True, TypeError),
        (True, 32, TypeError),
    ],
)
def test_validate_custom_launch_spec_rejects_bad_thread_counts(
    global_threads: object,
    local_threads: object,
    exc_type: type[Exception],
) -> None:
    bad_spec = _spec(
        global_threads=cast("int", global_threads),
        local_threads=cast("int", local_threads),
    )
    with pytest.raises(exc_type):
        validate_custom_launch_spec(bad_spec)


def test_validate_custom_launch_spec_rejects_bad_spans_and_aliasing_hazards() -> None:
    with pytest.raises(TypeError, match="read_spans"):
        validate_custom_launch_spec(_spec(read_spans=[(0x1000, 16)]))
    with pytest.raises(TypeError, match=r"write_spans\[0\]"):
        validate_custom_launch_spec(_spec(write_spans=((0x1000,),)))
    with pytest.raises(TypeError, match=r"read_spans\[0\]"):
        validate_custom_launch_spec(_spec(read_spans=((True, 16),)))
    with pytest.raises(ValueError, match="va must be positive"):
        validate_custom_launch_spec(_spec(read_spans=((0, 16),)))
    with pytest.raises(ValueError, match="nbytes must be positive"):
        validate_custom_launch_spec(_spec(write_spans=((0x1000, 0),)))
    with pytest.raises(ValueError, match="overflows 64-bit"):
        validate_custom_launch_spec(_spec(read_spans=(((1 << 64) - 8, 16),)))

    adjacent = validate_custom_launch_spec(
        _spec(read_spans=(), write_spans=((0x2000, 64), (0x2040, 64)))
    )
    assert adjacent == ((0x2000, 64), (0x2040, 64))

    with pytest.raises(ValueError, match="overlaps write_spans"):
        validate_custom_launch_spec(_spec(read_spans=(), write_spans=((0x2000, 64), (0x2020, 64))))
    with pytest.raises(ValueError, match="overlaps write_spans"):
        validate_custom_launch_spec(_spec(read_spans=(), write_spans=((0x2000, 64), (0x2000, 64))))

    for bad_read in ((0x2010, 16), (0x2000, 128), (0x1FE0, 64), (0x2020, 64)):
        with pytest.raises(ValueError, match="partially overlaps"):
            validate_custom_launch_spec(_spec(read_spans=(bad_read,), write_spans=((0x2000, 64),)))

    read_only = validate_custom_launch_spec(
        _spec(read_spans=((0x3000, 64), (0x3010, 32)), write_spans=((0x4000, 64),))
    )
    assert read_only == ((0x4000, 64), (0x3000, 64), (0x3010, 32))


def test_memory_context_rejects_bad_specs_and_unallocated_vas_without_poisoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, session = _device_context(monkeypatch)
    live_va = context.allocate(256)

    with pytest.raises(ValueError, match="scratch"):
        context.run_amd_custom_kernel(
            _spec(
                kernel=_kernel(private_segment_size=64),
                read_spans=(),
                write_spans=((live_va, 256),),
            )
        )

    # Misaligned entry_point (COMPUTE_PGM_LO 256-byte boundary) and out-of-range u32 rsrc words
    # are rejected during pure host validation before entering _dispatch_guard.
    with pytest.raises(ValueError, match="aligned to 256"):
        context.run_amd_custom_kernel(
            _spec(
                kernel=_kernel(entry_point=4),
                read_spans=(),
                write_spans=((live_va, 256),),
            )
        )
    with pytest.raises(ValueError, match="rsrc1"):
        context.run_amd_custom_kernel(
            _spec(
                kernel=_kernel(rsrc1=-1),
                read_spans=(),
                write_spans=((live_va, 256),),
            )
        )
    with pytest.raises(ValueError, match="rsrc2"):
        context.run_amd_custom_kernel(
            _spec(
                kernel=_kernel(rsrc2=1 << 32),
                read_spans=(),
                write_spans=((live_va, 256),),
            )
        )

    with pytest.raises(ValueError, match="partially overlaps"):
        context.run_amd_custom_kernel(
            _spec(
                read_spans=((live_va, 128),),
                write_spans=((live_va, 256),),
            )
        )

    unallocated_va = live_va + 0x10_0000
    with pytest.raises(AllocationNotFoundError):
        context.run_amd_custom_kernel(
            _spec(
                read_spans=((unallocated_va, 64),),
                write_spans=((live_va, 64),),
            )
        )

    with pytest.raises(MemoryAccessBoundsError):
        context.run_amd_custom_kernel(
            _spec(
                read_spans=(),
                write_spans=((live_va + 128, 256),),
            )
        )

    assert session.doorbell_wptrs == []
    assert context.query()

    second_va = context.allocate(256)
    context.run_amd_custom_kernel(
        _spec(
            kernel=_kernel(kernarg_segment_size=20),
            kernargs=struct.pack("<QQI", live_va, second_va, 1),
            read_spans=((live_va, 256),),
            write_spans=((second_va, 256),),
        )
    )
    context.synchronize()
    assert len(session.doorbell_wptrs) == 1
    assert context.stream_counters().launches == 1

    context.free(second_va)
    context.free(live_va)
    context.close()
    assert session.closed


def test_memory_context_eager_batching_synchronous_and_verify_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch_options = StreamOptions(
        in_stream_visibility=True,
        host_flush_requires_idle=False,
        async_submit=True,
        async_free=True,
        batch_dispatches=4,
    )
    context, session = _device_context(monkeypatch, stream_options=batch_options)
    buf_va = context.allocate(1024)

    for step in range(3):
        context.run_amd_custom_kernel(
            _spec(
                kernel=_kernel(kernarg_segment_size=12),
                kernargs=struct.pack("<QI", buf_va, step),
                local_threads=64,
                global_threads=256,
                read_spans=((buf_va, 1024),),
                write_spans=((buf_va, 1024),),
                kernel_name="rng_advance",
                sizes=(256,),
            )
        )
    assert session.doorbell_wptrs == []
    context.synchronize()
    assert len(session.doorbell_wptrs) == 1
    counters = context.stream_counters()
    assert counters.launches == 3
    assert counters.batches == 1
    assert counters.image_uploads == 1
    context.free(buf_va)
    context.close()

    sync_context, sync_session = _device_context(
        monkeypatch, stream_options=StreamOptions(synchronous=True)
    )
    sync_va = sync_context.allocate(128)
    sync_context.run_amd_custom_kernel(
        _spec(
            kernel=_kernel(kernarg_segment_size=16),
            kernargs=struct.pack("<QII", sync_va, 32, 7),
            local_threads=32,
            global_threads=32,
            read_spans=((sync_va, 128),),
            write_spans=((sync_va, 128),),
        )
    )
    sync_context.synchronize()
    assert len(sync_session.doorbell_wptrs) == 1
    sync_context.free(sync_va)
    sync_context.close()

    verify_options = replace(DEFAULT_STREAM_OPTIONS, verify=True)
    verify_context, verify_session = _device_context(monkeypatch, stream_options=verify_options)
    verify_va = verify_context.allocate(128)
    verify_context.run_amd_custom_kernel(
        _spec(
            read_spans=(),
            write_spans=((verify_va, 128),),
        )
    )
    verify_context.synchronize()
    assert verify_context.stream_counters().verify_skipped == 1
    assert verify_context.stream_counters().launches == 1
    assert len(verify_session.doorbell_wptrs) == 1
    verify_context.free(verify_va)
    verify_context.close()


def test_memory_context_stream_graph_captures_and_replays_custom_launches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, session = _device_context(monkeypatch)
    param_va = context.allocate(512)
    grad_va = context.allocate(512)
    kernel_a = _kernel(group_segment_size=4096, kernarg_segment_size=24)
    kernel_b = _kernel(
        image=b"\x05\x06\x07\x08" * 128,
        group_segment_size=0,
        kernarg_segment_size=16,
    )
    args_a = struct.pack("<QQQ", param_va, grad_va + 256, 64)
    args_b = struct.pack("<QQ", param_va, 128)

    graph = context.graph_capture_begin()
    assert context.is_capturing()
    doorbells_before = list(session.doorbell_wptrs)

    with launch_label("barbell.fused_step"):
        context.run_amd_custom_kernel(
            AmdCustomLaunchSpec(
                kernel=kernel_a,
                kernargs=args_a,
                global_threads=256,
                local_threads=128,
                read_spans=((param_va, 512), (grad_va + 256, 256)),
                write_spans=((param_va, 512),),
                kernel_name="fused_grad_step",
                sizes=(128,),
            )
        )
    context.run_amd_custom_kernel(
        AmdCustomLaunchSpec(
            kernel=kernel_b,
            kernargs=args_b,
            global_threads=64,
            local_threads=64,
            read_spans=((param_va, 512),),
            write_spans=((param_va, 512),),
            kernel_name="post_scale",
            sizes=(128, 1),
        )
    )

    assert session.doorbell_wptrs == doorbells_before
    assert {param_va, grad_va} <= graph.referenced
    assert len(graph.launches) == 2
    first, second = graph.launches
    assert first.kernel == kernel_a
    assert first.kernargs == args_a
    assert first.global_threads == 256
    assert first.local_threads == 128
    assert first.label == "barbell.fused_step"
    assert first.kernel_name == "fused_grad_step"
    assert first.sizes == (128,)
    assert second.kernel == kernel_b
    assert second.kernargs == args_b
    assert second.local_threads == 64
    assert second.label == "post_scale"
    assert second.kernel_name == "post_scale"
    assert second.sizes == (128, 1)

    context.graph_capture_end(graph)
    assert graph.state is StreamGraphState.READY
    assert graph.command_dwords > 0

    context.free(grad_va)
    probe_va = context.allocate(512)
    assert probe_va != grad_va

    context.graph_replay(graph)
    context.synchronize()
    assert context.stream_counters().graph_replays == 1
    assert context.stream_counters().graph_launches == 2

    context.graph_reset(graph)
    context.free(probe_va)
    context.free(param_va)
    context.close()


def test_fake_memory_context_run_amd_custom_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeMemoryContext()
    in_va = fake.allocate(16)
    out_va = fake.allocate(16)
    fake.write_va(in_va, struct.pack("<4f", 1.0, 2.0, 3.0, 4.0))

    with pytest.raises(AllocationNotFoundError):
        fake.run_amd_custom_kernel(
            _spec(read_spans=((in_va + 0x10_0000, 16),), write_spans=((out_va, 16),))
        )
    with pytest.raises(MemoryAccessBoundsError):
        fake.run_amd_custom_kernel(_spec(read_spans=((in_va, 32),), write_spans=((out_va, 16),)))

    spec = _spec(
        kernel=_kernel(kernarg_segment_size=16),
        kernargs=struct.pack("<QQ", in_va, out_va),
        read_spans=((in_va, 16),),
        write_spans=((out_va, 16),),
        kernel_name="double_f32",
        sizes=(4,),
    )

    def evaluate() -> None:
        vals = struct.unpack("<4f", fake.read_va(in_va, 16))
        fake.write_va(out_va, struct.pack("<4f", *(v * 2.0 for v in vals)))

    fake.run_amd_custom_kernel(spec, evaluator=evaluate)
    assert fake.custom_launches == [spec]
    assert struct.unpack("<4f", fake.read_va(out_va, 16)) == (2.0, 4.0, 6.0, 8.0)

    monkeypatch.setattr(fake, "is_capturing", lambda: True)
    fake.run_amd_custom_kernel(
        spec,
        evaluator=lambda: fake.write_va(out_va, struct.pack("<4f", 0.0, 0.0, 0.0, 0.0)),
    )
    assert len(fake.custom_launches) == 2
    assert fake.captured_custom_launches == [spec]
    assert struct.unpack("<4f", fake.read_va(out_va, 16)) == (2.0, 4.0, 6.0, 8.0)


def test_allow_empty_spans_explicit_opt_in_for_bufferless_zero_arg_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    zero_arg_kernel = _kernel(
        rsrc2=0x00000080,
        kernarg_segment_size=0,
        kernel_code_properties=KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32,
    )
    with pytest.raises(ValueError, match="allow_empty_spans"):
        validate_custom_launch_spec(
            AmdCustomLaunchSpec(
                kernel=zero_arg_kernel,
                kernargs=b"",
                global_threads=64,
                local_threads=64,
                read_spans=(),
                write_spans=(),
                kernel_name="barrier_probe",
            )
        )

    valid_empty = AmdCustomLaunchSpec(
        kernel=zero_arg_kernel,
        kernargs=b"",
        global_threads=64,
        local_threads=64,
        read_spans=(),
        write_spans=(),
        kernel_name="barrier_probe",
        allow_empty_spans=True,
    )
    assert validate_custom_launch_spec(valid_empty) == ()

    context, session = _device_context(monkeypatch)
    context.run_amd_custom_kernel(valid_empty)
    context.synchronize()
    assert len(session.doorbell_wptrs) == 1
    context.close()


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"entry_point": 64}, "aligned to 256"),
        ({"rsrc2": 0x00000084 | RSRC2_SCRATCH_EN}, "SCRATCH_EN"),
        ({"rsrc2": 0x00000084 | RSRC2_TRAP_PRESENT}, "TRAP_PRESENT"),
        ({"rsrc2": 0x00000080 | (4 << 1)}, "USER_SGPR"),
        ({"rsrc2": 0x00000080 | (1 << 1)}, "USER_SGPR"),
        (
            {"kernel_code_properties": KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32},
            "ENABLE_SGPR_KERNARG_SEGMENT_PTR",
        ),
        (
            {
                "kernel_code_properties": (
                    KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32
                    | KernelCodeProperties.ENABLE_SGPR_QUEUE_PTR
                )
            },
            "ENABLE_SGPR_QUEUE_PTR",
        ),
        (
            {
                "kernel_code_properties": (
                    KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32
                    | KernelCodeProperties.ENABLE_SGPR_DISPATCH_ID
                )
            },
            "ENABLE_SGPR_DISPATCH_ID",
        ),
        (
            {
                "kernel_code_properties": (
                    KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32
                    | KernelCodeProperties.ENABLE_SGPR_FLAT_SCRATCH_INIT
                )
            },
            "ENABLE_SGPR_FLAT_SCRATCH_INIT",
        ),
        (
            {
                "kernel_code_properties": (
                    KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32
                    | KernelCodeProperties.USES_DYNAMIC_STACK
                )
            },
            "USES_DYNAMIC_STACK",
        ),
    ],
)
def test_queue_controller_validate_kernel_blocks_unsupported_abi_bits(
    changes: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(AmdQueueStateError, match=match):
        AmdQueueController._validate_kernel(
            _kernel(**changes),
            label="custom",
            min_kernarg=0,
        )


def test_comgr_compiled_queue_ptr_kernel_is_rejected_by_custom_and_queue_validators() -> None:
    source = r"""
    extern "C" __attribute__((global)) void leak_queue_ptr(unsigned long long* out) {
      out[0] = (unsigned long long)__builtin_amdgcn_queue_ptr();
    }
    """
    try:
        hsaco = compile_hip(source, arch="gfx1200")
    except CompileError as error:
        pytest.skip(f"COMGR cannot compile gfx1200 kernels here: {error}")

    bad_image = load_hsaco(hsaco, kernel_name="leak_queue_ptr")
    assert bad_image.kernel_code_properties & KernelCodeProperties.ENABLE_SGPR_QUEUE_PTR
    assert bad_image.user_sgpr_count > 2

    with pytest.raises(ValueError, match="ENABLE_SGPR_QUEUE_PTR"):
        validate_custom_launch_spec(
            AmdCustomLaunchSpec(
                kernel=bad_image,
                kernargs=b"\x00" * bad_image.kernarg_segment_size,
                global_threads=64,
                local_threads=64,
                write_spans=((0x7000_0000_0000, 64),),
                kernel_name="leak_queue_ptr",
            )
        )

    with pytest.raises(AmdQueueStateError, match="ENABLE_SGPR_QUEUE_PTR"):
        AmdQueueController._validate_kernel(
            bad_image,
            label="leak_queue_ptr",
            min_kernarg=0,
        )


def test_resolve_and_validate_3d_custom_launch_dimensions() -> None:
    assert AMD_CUSTOM_MAX_GRID_X == 0xFFFFFFFF
    assert AMD_CUSTOM_MAX_GRID_YZ == 0xFFFF

    spec_3d = AmdCustomLaunchSpec(
        kernel=_kernel(),
        kernargs=b"\x00" * 24,
        global_size=(64, 48, 6),
        local_size=(16, 16, 2),
        write_spans=((0x7000_0000_1000, 1024),),
        kernel_name="tile_3d_512",
    )
    assert resolve_custom_launch_dimensions(spec_3d) == ((64, 48, 6), (16, 16, 2))
    assert validate_custom_launch_spec(spec_3d) == ((0x7000_0000_1000, 1024),)

    spec_1024 = replace(spec_3d, global_size=(64, 32, 4), local_size=(32, 16, 2))
    assert resolve_custom_launch_dimensions(spec_1024) == ((64, 32, 4), (32, 16, 2))
    validate_custom_launch_spec(spec_1024)

    spec_96 = replace(spec_3d, global_size=(24, 16, 3), local_size=(12, 8, 1))
    assert resolve_custom_launch_dimensions(spec_96) == ((24, 16, 3), (12, 8, 1))
    validate_custom_launch_spec(spec_96)

    # X grid allows > 65,535 workgroups, and Y/Z grids allow up to exact 65,535 workgroups.
    boundary = replace(
        spec_3d,
        global_size=(70000 * 32, 65535 * 2, 65535),
        local_size=(32, 2, 1),
    )
    assert resolve_custom_launch_dimensions(boundary) == (
        (70000 * 32, 65535 * 2, 65535),
        (32, 2, 1),
    )

    with pytest.raises(ValueError, match="global_threads"):
        validate_custom_launch_spec(
            replace(spec_3d, global_threads=None, global_size=None, local_size=None)
        )
    with pytest.raises(ValueError, match="mix"):
        validate_custom_launch_spec(replace(spec_3d, global_threads=64))
    with pytest.raises(ValueError, match="mix"):
        validate_custom_launch_spec(replace(spec_3d, local_threads=64))
    with pytest.raises(ValueError, match="both global_size and local_size"):
        validate_custom_launch_spec(replace(spec_3d, local_size=None))
    with pytest.raises(ValueError, match="both global_size and local_size"):
        validate_custom_launch_spec(replace(spec_3d, global_size=None))

    with pytest.raises(TypeError, match="global_size"):
        validate_custom_launch_spec(replace(spec_3d, global_size=[64, 48, 6]))
    with pytest.raises(TypeError, match="local_size"):
        validate_custom_launch_spec(replace(spec_3d, local_size=(True, 32, 1)))
    with pytest.raises(ValueError, match="3 dimensions"):
        validate_custom_launch_spec(replace(spec_3d, global_size=(64, 48)))
    with pytest.raises(ValueError, match="3 dimensions"):
        validate_custom_launch_spec(replace(spec_3d, local_size=(16, 16, 2, 1)))

    for bad_global, bad_local in (
        ((64, 64, 1), (0, 32, 1)),
        ((2048, 1, 1), (2048, 1, 1)),
        ((64, 64, 1), (32, 32, 2)),
        ((16, 1, 1), (16, 1, 1)),
        ((48, 1, 1), (8, 6, 1)),
        ((65, 48, 6), (16, 16, 2)),
        ((64, 49, 6), (16, 16, 2)),
        ((64, 48, 7), (16, 16, 2)),
        ((0, 16, 2), (16, 16, 2)),
        ((1 << 32, 16, 2), (16, 16, 2)),
    ):
        with pytest.raises(ValueError, match=r"local_size|global_size"):
            validate_custom_launch_spec(
                replace(spec_3d, global_size=bad_global, local_size=bad_local)
            )


def test_3d_launch_rejects_yz_grid_above_65535() -> None:
    y_overflow = AmdCustomLaunchSpec(
        kernel=_kernel(),
        kernargs=b"\x00" * 24,
        global_size=(32, 65536 * 2, 1),
        local_size=(32, 2, 1),
        write_spans=((0x7000_0000_1000, 1024),),
        kernel_name="ttmp7_y_overflow",
    )
    with pytest.raises(ValueError, match="65535"):
        validate_custom_launch_spec(y_overflow)

    z_overflow = replace(
        y_overflow,
        global_size=(32, 2, 65536 * 4),
        local_size=(32, 2, 4),
        kernel_name="ttmp7_z_overflow",
    )
    with pytest.raises(ValueError, match="65535"):
        validate_custom_launch_spec(z_overflow)


def test_validate_custom_launch_spec_enforces_note_workgroup_and_hidden_args() -> None:
    capped = _kernel(max_flat_workgroup_size=256)
    validate_custom_launch_spec(_spec(kernel=capped, local_threads=256, global_threads=512))
    validate_custom_launch_spec(
        AmdCustomLaunchSpec(
            kernel=capped,
            kernargs=b"\x00" * 24,
            global_size=(32, 16, 2),
            local_size=(16, 16, 1),
            write_spans=((0x7000_0000_1000, 1024),),
        )
    )
    with pytest.raises(ValueError, match="max_flat_workgroup_size"):
        validate_custom_launch_spec(_spec(kernel=capped, local_threads=512, global_threads=512))
    with pytest.raises(ValueError, match="max_flat_workgroup_size"):
        validate_custom_launch_spec(
            AmdCustomLaunchSpec(
                kernel=capped,
                kernargs=b"\x00" * 24,
                global_size=(32, 16, 2),
                local_size=(16, 16, 2),
                write_spans=((0x7000_0000_1000, 1024),),
            )
        )
    with pytest.raises(TypeError, match="max_flat_workgroup_size"):
        validate_custom_launch_spec(_spec(kernel=_kernel(max_flat_workgroup_size=True)))
    with pytest.raises(TypeError, match="has_hidden_kernargs"):
        validate_custom_launch_spec(_spec(kernel=_kernel(has_hidden_kernargs="yes")))

    source = r"""
    extern "C" __attribute__((global, amdgpu_flat_work_group_size(256, 256)))
    void bounded_256(float* out) {
      out[__builtin_amdgcn_workitem_id_x()] = 1.0f;
    }

    extern "C" __attribute__((global, amdgpu_flat_work_group_size(64, 64)))
    void uses_hidden_wg_size(float* out) {
      unsigned int i = __builtin_amdgcn_workitem_id_x() +
                       __builtin_amdgcn_workgroup_id_x() * __builtin_amdgcn_workgroup_size_x();
      out[i] = 2.0f;
    }
    """
    try:
        hsaco = compile_hip(source, arch="gfx1200")
    except CompileError as error:
        pytest.skip(f"COMGR cannot compile gfx1200 kernels here: {error}")

    bounded_img = load_hsaco(hsaco, kernel_name="bounded_256")
    validate_custom_launch_spec(
        AmdCustomLaunchSpec(
            kernel=bounded_img,
            kernargs=b"\x00" * bounded_img.kernarg_segment_size,
            global_threads=256,
            local_threads=256,
            write_spans=((0x7000_0000_0000, 1024),),
            kernel_name="bounded_256",
        )
    )
    with pytest.raises(ValueError, match="max_flat_workgroup_size"):
        validate_custom_launch_spec(
            AmdCustomLaunchSpec(
                kernel=bounded_img,
                kernargs=b"\x00" * bounded_img.kernarg_segment_size,
                global_threads=512,
                local_threads=512,
                write_spans=((0x7000_0000_0000, 1024),),
                kernel_name="bounded_256",
            )
        )

    hidden_img = load_hsaco(hsaco, kernel_name="uses_hidden_wg_size")
    assert hidden_img.has_hidden_kernargs is True
    with pytest.raises(ValueError, match="hidden kernargs"):
        validate_custom_launch_spec(
            AmdCustomLaunchSpec(
                kernel=hidden_img,
                kernargs=b"\x00" * hidden_img.kernarg_segment_size,
                global_threads=64,
                local_threads=64,
                write_spans=((0x7000_0000_0000, 256),),
                kernel_name="uses_hidden_wg_size",
            )
        )


def test_validate_custom_launch_spec_unbounded_max_image_bytes_for_200kib_megakernel() -> None:
    mega_kernel = _kernel(
        image=b"\x90\x00\x00\x00" * ((200 * 1024) // 4),
        entry_point=0x100,
    )
    mega_spec = _spec(kernel=mega_kernel, local_threads=1024, global_threads=2048)

    with pytest.raises(ValueError, match="exceeds 131072"):
        validate_custom_launch_spec(mega_spec)

    spans = validate_custom_launch_spec(mega_spec, max_image_bytes=None)
    assert spans == ((0x7000_0000_1000, 1024), (0x7000_0000_0000, 1024))
    assert validate_custom_launch_spec(mega_spec, max_image_bytes=262144) == spans

    empty_opt_in = replace(mega_spec, read_spans=(), write_spans=())
    assert (
        validate_custom_launch_spec(
            empty_opt_in,
            allow_empty_spans=True,
            max_image_bytes=None,
        )
        == ()
    )

    with pytest.raises(ValueError, match="aligned to 256"):
        validate_custom_launch_spec(
            replace(mega_spec, kernel=replace(mega_kernel, entry_point=64)),
            max_image_bytes=None,
        )
    with pytest.raises(TypeError, match="max_image_bytes"):
        validate_custom_launch_spec(mega_spec, max_image_bytes=True)
    with pytest.raises(ValueError, match="max_image_bytes"):
        validate_custom_launch_spec(mega_spec, max_image_bytes=0)


def test_memory_context_dispatches_and_captures_3d_and_128kib_custom_kernels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, session = _device_context(monkeypatch)
    buf_va = context.allocate(4096)
    kernel_128k = _kernel(
        image=b"\x01\x02\x03\x04" * (AMD_CUSTOM_MAX_IMAGE_BYTES // 4),
        kernarg_segment_size=16,
    )
    spec_3d = AmdCustomLaunchSpec(
        kernel=kernel_128k,
        kernargs=struct.pack("<QQ", buf_va, 1),
        global_size=(64, 48, 6),
        local_size=(16, 16, 2),
        read_spans=((buf_va, 4096),),
        write_spans=((buf_va, 4096),),
        kernel_name="megakernel_3d_128k",
        sizes=(64, 48, 6),
    )

    context.run_amd_custom_kernel(spec_3d)
    context.synchronize()
    assert len(session.doorbell_wptrs) == 1
    assert context.stream_counters().launches == 1

    graph = context.graph_capture_begin()
    context.run_amd_custom_kernel(spec_3d)
    assert len(graph.launches) == 1
    recorded = graph.launches[0]
    assert recorded.effective_global_size == (64, 48, 6)
    assert recorded.effective_local_size == (16, 16, 2)
    assert recorded.local_threads == 512
    assert recorded.global_threads == 64 * 48 * 6
    context.graph_capture_end(graph)
    assert graph.kernarg_virtual != 0
    assert graph.kernarg_offsets == (64,)

    context.graph_replay(graph)
    context.synchronize()
    assert context.stream_counters().graph_replays == 1
    context.graph_reset(graph)
    context.free(buf_va)
    context.close()
