import contextlib
import struct
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from chestnut_pci.mmio import get_mmio_region
from chestnut_pci.pci import setup_pci_bars
from chestnut_runtime.amd_bar_memory import get_bar0_page_table_memory
from chestnut_runtime.amd_compiler import AmdKernelImage, compile_hip, load_hsaco
from chestnut_runtime.amd_gfx import AmdGfxReadiness, read_amd_gfx
from chestnut_runtime.amd_gmc import init_gc_hub, read_mc_base
from chestnut_runtime.amd_mapping import plan_amd_scratch_carve_out
from chestnut_runtime.amd_page_tables import PAGE_TABLE_SIZE
from chestnut_runtime.amd_pm4 import DispatchSpec, encode_timed_dispatch, write_ring
from chestnut_runtime.amd_queue import (
    _PHYSICAL_ADDRESS_MASK,
    _POINTER_SIZE,
    _QUEUE_ALLOCATION_COUNT,
    _RING_DWORD_COUNT,
    _U32_MAX,
    AmdQueueController,
    AmdQueueStateError,
    _QueueMapping,
    _validate_completion_value,
    _validate_timeout,
    _validated_instances,
)
from chestnut_runtime.amd_smu import restore_amd_default_clocks, set_amd_high_performance
from chestnut_runtime.amd_state import BootState, read_amd_state
from chestnut_runtime.amd_tlb import flush_gc_tlb, flush_mm_tlb, read_vmid0_state
from chestnut_runtime.amd_vm import VmLevel, align_up

if TYPE_CHECKING:
    from collections.abc import Iterable

    from chestnut_pci.pci import PciBarInfo
    from chestnut_pci.usb_session import PciTransport
    from chestnut_runtime.amd_discovery import AmdDiscovery

WMMA_TILE_M = 128
WMMA_TILE_N = 128
WMMA_LOCAL_THREADS = 128
GPU_CLOCK_TICKS_PER_MICROSECOND = 100

_TM = 4
_TN = 4
_WN = 2
_BK = 16
_LBK = 64
_PAD = 8
_LDS_STRIDE = _LBK + _PAD
_LDS_BYTES = (WMMA_TILE_M + WMMA_TILE_N) * _LDS_STRIDE * 2
_READBACK_ROWS = 64
_POINTER_COUNT = 3
_MIN_KERNARG_SIZE = _POINTER_COUNT * 8
_DEFAULT_TIMEOUT_SECONDS = 5.0
_DEFAULT_COMPLETION_VALUE = 1
_DEFAULT_WARMUPS = 3
_DEFAULT_ITERATIONS = 7
_VM_TABLE_ALLOCATION_COUNT = 3
_LARGE_PAGE_SIZE = 1 << 21
_LARGE_PAGE_TLB_FRAGMENT = 9
_TIMESTAMP_BYTES = 2 * _POINTER_SIZE
_MAX_DISPATCHES = PAGE_TABLE_SIZE // _TIMESTAMP_BYTES


def _validate_n(n: int) -> None:
    if n <= 0 or n % WMMA_TILE_M or n % WMMA_TILE_N:
        msg = f"WMMA N must be a positive multiple of {WMMA_TILE_M}, got {n}"
        raise ValueError(msg)


def _large_page_allocation_sizes(kernel: AmdKernelImage, n: int) -> tuple[int, int]:
    return align_up(len(kernel.image), _LARGE_PAGE_SIZE), align_up(n * n * 2, _LARGE_PAGE_SIZE)


def _minimum_scratch_size(kernel: AmdKernelImage, n: int) -> int:
    image_size, matrix_allocation_size = _large_page_allocation_sizes(kernel, n)
    small_allocation_count = _QUEUE_ALLOCATION_COUNT + 2 + _VM_TABLE_ALLOCATION_COUNT
    return (
        small_allocation_count * PAGE_TABLE_SIZE
        + image_size
        + 3 * matrix_allocation_size
        + _LARGE_PAGE_SIZE
    )


def wmma_kernel_source(n: int) -> str:
    _validate_n(n)
    return f"""
#include "chestnut_common.hip.h"

typedef long unsigned int size_t;
typedef unsigned int u32;
typedef _Float16 half;
typedef half half8 __attribute__((ext_vector_type(8)));
typedef float float8 __attribute__((ext_vector_type(8)));
#define BM {WMMA_TILE_M}u
#define BN {WMMA_TILE_N}u
#define BK {_BK}u
#define TM {_TM}u
#define TN {_TN}u
#define NN {n}u
#define LBK {_LBK}u
#define LDS_STRIDE {_LDS_STRIDE}u
#define THREADS {WMMA_LOCAL_THREADS}u

template <u32 ROWS>
__attribute__((device)) inline void stage_tile(
    half* dst, const half* __restrict__ src, u32 tid) {{
  constexpr u32 VPR = LBK / 8u;
  constexpr u32 PER_THREAD = ROWS * VPR / THREADS;
  static_assert(ROWS * VPR % THREADS == 0u, "tile must split evenly");
  half8 tmp[PER_THREAD];
  for (u32 i = 0; i < PER_THREAD; i++) {{
    const u32 v = tid + i * THREADS;
    tmp[i] = *(const half8*)(src + (size_t)(v / VPR) * NN + (size_t)((v % VPR) * 8u));
  }}
  for (u32 i = 0; i < PER_THREAD; i++) {{
    const u32 v = tid + i * THREADS;
    *(half8*)(dst + (v / VPR) * LDS_STRIDE + (v % VPR) * 8u) = tmp[i];
  }}
}}

extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, THREADS)))
hip_wmma(half* __restrict__ c, const half* __restrict__ a, const half* __restrict__ bt) {{
  __attribute__((shared, aligned(16))) half As[BM * LDS_STRIDE];
  __attribute__((shared, aligned(16))) half Bs[BN * LDS_STRIDE];
  const u32 tid = __builtin_amdgcn_workitem_id_x(), lane = tid % 32u, wave = tid / 32u;
  const u32 r = lane % 16u, g = lane / 16u;
  const u32 wrow = (wave / {_WN}u) * 16u * TM;
  const u32 wcol = (wave % {_WN}u) * 16u * TN;
  const u32 brow = __builtin_amdgcn_workgroup_id_y() * BM;
  const u32 bcol = __builtin_amdgcn_workgroup_id_x() * BN;
  float8 acc[TM][TN] = {{}};
  for (u32 k = 0; k < NN; k += LBK) {{
    stage_tile<BM>(As, a + (size_t)brow * NN + (size_t)k, tid);
    stage_tile<BN>(Bs, bt + (size_t)bcol * NN + (size_t)k, tid);
    chestnut_sync_wg();
    for (u32 ks = 0; ks < LBK; ks += 16u) {{
      half8 af[TM], bf[TN];
      for (u32 i = 0; i < TM; i++)
        af[i] = *(const half8*)(As + (wrow + i * 16u + r) * LDS_STRIDE + ks + 8u * g);
      for (u32 j = 0; j < TN; j++)
        bf[j] = *(const half8*)(Bs + (wcol + j * 16u + r) * LDS_STRIDE + ks + 8u * g);
      for (u32 i = 0; i < TM; i++)
        for (u32 j = 0; j < TN; j++)
          acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
              af[i], bf[j], acc[i][j]);
    }}
    chestnut_sync_wg();
  }}
  for (u32 i = 0; i < TM; i++)
    for (u32 j = 0; j < TN; j++)
      for (u32 e = 0; e < 8u; e++)
        c[(size_t)(brow + wrow + i * 16u + e + 8u * g) * NN +
          (size_t)(bcol + wcol + j * 16u + r)] = (half)acc[i][j][(int)e];
}}
"""


@dataclass(frozen=True, slots=True)
class AmdWmmaTiming:
    start_tick: int
    end_tick: int

    @property
    def elapsed_ticks(self) -> int:
        return self.end_tick - self.start_tick

    @property
    def elapsed_microseconds(self) -> float:
        return self.elapsed_ticks / GPU_CLOCK_TICKS_PER_MICROSECOND


@dataclass(frozen=True, slots=True)
class AmdWmmaResult:
    output: tuple[float, ...]
    n: int
    dispatch: DispatchSpec
    wptr: int
    warmup_timings: tuple[AmdWmmaTiming, ...]
    timings: tuple[AmdWmmaTiming, ...]
    remaining_table_physical_addresses: tuple[int, ...]

    @property
    def best_timing(self) -> AmdWmmaTiming:
        return min(self.timings, key=lambda timing: timing.elapsed_ticks)

    @property
    def best_tflops(self) -> float:
        elapsed_seconds = self.best_timing.elapsed_microseconds / 1_000_000
        return 2 * self.n**3 / elapsed_seconds / 1e12


def _validate_wmma_execution(  # noqa: PLR0913
    input_a: bytes,
    input_bt: bytes,
    input_c: bytes,
    *,
    n: int,
    timeout: float,
    completion_value: int,
    warmups: int,
    iterations: int,
) -> int:
    _validate_n(n)
    matrix_bytes = n * n * 2
    if any(len(matrix) != matrix_bytes for matrix in (input_a, input_bt, input_c)):
        msg = f"AMD WMMA A, Bt, and C inputs must each contain {matrix_bytes} bytes"
        raise AmdQueueStateError(msg)
    _validate_timeout(timeout)
    if warmups < 0 or iterations <= 0:
        msg = (
            f"WMMA warmups must be nonnegative and iterations positive, got {warmups}, {iterations}"
        )
        raise AmdQueueStateError(msg)
    dispatch_count = warmups + iterations
    if dispatch_count > _MAX_DISPATCHES:
        msg = f"WMMA dispatch count must not exceed {_MAX_DISPATCHES}, got {dispatch_count}"
        raise AmdQueueStateError(msg)
    _validate_completion_value(completion_value)
    if completion_value + dispatch_count - 1 > _U32_MAX:
        msg = "AMD WMMA completion values would overflow u32"
        raise AmdQueueStateError(msg)
    return dispatch_count


class AmdWmmaController(AmdQueueController):
    def _submit(
        self,
        commands: tuple[int, ...],
        *,
        ring_physical_address: int,
        wptr_physical_address: int,
        doorbell_bar2_byte_offset: int,
        wptr: int,
    ) -> int:
        submission = write_ring(commands, ring_dwords=_RING_DWORD_COUNT, wptr=wptr)
        return self._write_submission(
            submission,
            ring_physical_address,
            wptr_physical_address,
            doorbell_bar2_byte_offset,
        )

    def execute(  # noqa: PLR0913
        self,
        kernel: AmdKernelImage,
        input_a: bytes,
        input_bt: bytes,
        input_c: bytes,
        *,
        n: int,
        timeout: float = _DEFAULT_TIMEOUT_SECONDS,
        completion_value: int = _DEFAULT_COMPLETION_VALUE,
        warmups: int = _DEFAULT_WARMUPS,
        iterations: int = _DEFAULT_ITERATIONS,
    ) -> AmdWmmaResult:
        dispatch_count = _validate_wmma_execution(
            input_a,
            input_bt,
            input_c,
            n=n,
            timeout=timeout,
            completion_value=completion_value,
            warmups=warmups,
            iterations=iterations,
        )
        self._validate_kernel(
            kernel, label="WMMA", min_kernarg=_MIN_KERNARG_SIZE, lds_bytes=_LDS_BYTES
        )
        resources = self._begin()
        try:
            pages = self._allocate_queue_pages(resources)
            image_size, matrix_allocation_size = _large_page_allocation_sizes(kernel, n)
            image_physical = self._allocate(resources, image_size, _LARGE_PAGE_SIZE)
            a_physical, bt_physical, c_physical = (
                self._allocate(resources, matrix_allocation_size, _LARGE_PAGE_SIZE)
                for _ in range(3)
            )
            kernarg_physical = self._allocate(resources, PAGE_TABLE_SIZE, PAGE_TABLE_SIZE)
            timing_physical = self._allocate(resources, PAGE_TABLE_SIZE, PAGE_TABLE_SIZE)

            image_virtual = align_up(self._queue_end_virtual_address, _LARGE_PAGE_SIZE)
            a_virtual = image_virtual + image_size
            bt_virtual = a_virtual + matrix_allocation_size
            c_virtual = bt_virtual + matrix_allocation_size
            kernarg_virtual = c_virtual + matrix_allocation_size
            timing_virtual = kernarg_virtual + PAGE_TABLE_SIZE
            mappings = [
                _QueueMapping(kernarg_virtual, kernarg_physical),
                _QueueMapping(timing_virtual, timing_physical),
            ]
            for virtual_base, physical_base, size in (
                (image_virtual, image_physical, image_size),
                (a_virtual, a_physical, matrix_allocation_size),
                (bt_virtual, bt_physical, matrix_allocation_size),
                (c_virtual, c_physical, matrix_allocation_size),
            ):
                mappings.extend(
                    _QueueMapping(
                        virtual_base + offset,
                        physical_base + offset,
                        VmLevel.PDB0,
                        _LARGE_PAGE_TLB_FRAGMENT,
                    )
                    for offset in range(0, size, _LARGE_PAGE_SIZE)
                )
            kernargs = struct.pack("<QQQ", c_virtual, a_virtual, bt_virtual).ljust(
                kernel.kernarg_segment_size, b"\0"
            )
            plan = self._open_queue(
                resources,
                pages,
                extra_mappings=mappings,
                uploads=(
                    (image_physical, kernel.image),
                    (a_physical, input_a),
                    (bt_physical, input_bt),
                    (c_physical, input_c),
                    (kernarg_physical, kernargs),
                    (timing_physical, bytes(dispatch_count * _TIMESTAMP_BYTES)),
                ),
            )
            spec = DispatchSpec(
                program_base=image_virtual,
                entry_point=kernel.entry_point,
                kernarg_address=kernarg_virtual,
                completion_address=self._completion_virtual_address,
                rsrc1=kernel.rsrc1,
                rsrc2=kernel.rsrc2,
                rsrc3=kernel.rsrc3,
                global_size=(
                    n // WMMA_TILE_N * WMMA_LOCAL_THREADS,
                    n // WMMA_TILE_M,
                    1,
                ),
                local_size=(WMMA_LOCAL_THREADS, 1, 1),
                wave32=kernel.wave32,
                completion_value=completion_value,
            )
            wptr = 0
            for index in range(dispatch_count):
                current_spec = replace(spec, completion_value=completion_value + index)
                commands = encode_timed_dispatch(
                    current_spec,
                    start_address=timing_virtual + index * _TIMESTAMP_BYTES,
                    end_address=timing_virtual + index * _TIMESTAMP_BYTES + _POINTER_SIZE,
                )
                wptr = self._submit(
                    commands,
                    ring_physical_address=pages.ring_physical_address,
                    wptr_physical_address=pages.wptr_physical_address,
                    doorbell_bar2_byte_offset=plan.doorbell_bar2_byte_offset,
                    wptr=wptr,
                )
                self._poll_value(
                    pages.completion_physical_address,
                    completion_value + index,
                    timeout,
                    label="WMMA completion",
                )

            timing_bytes = self._vram.read(timing_physical, dispatch_count * _TIMESTAMP_BYTES)
            output_bytes = self._vram.read(c_physical, _READBACK_ROWS * n * 2)
        finally:
            self._teardown(resources, timeout)

        raw_timings = struct.unpack(f"<{2 * dispatch_count}Q", timing_bytes)
        all_timings = tuple(
            AmdWmmaTiming(raw_timings[index], raw_timings[index + 1])
            for index in range(0, len(raw_timings), 2)
        )
        for timing in all_timings:
            if timing.elapsed_ticks <= 0:
                msg = f"AMD WMMA GPU clock did not advance: {timing!r}"
                raise AmdQueueStateError(msg)
        return AmdWmmaResult(
            output=struct.unpack(f"<{_READBACK_ROWS * n}e", output_bytes),
            n=n,
            dispatch=spec,
            wptr=wptr,
            warmup_timings=all_timings[:warmups],
            timings=all_timings[warmups:],
            remaining_table_physical_addresses=resources.manager.table_physical_addresses,
        )


def run_amd_wmma(  # noqa: PLR0913
    session: "PciTransport",
    discovery: "AmdDiscovery",
    input_a: bytes,
    input_bt: bytes,
    input_c: bytes,
    *,
    n: int,
    bars: "Iterable[PciBarInfo] | None" = None,
    timeout: float = _DEFAULT_TIMEOUT_SECONDS,
    completion_value: int = _DEFAULT_COMPLETION_VALUE,
    warmups: int = _DEFAULT_WARMUPS,
    iterations: int = _DEFAULT_ITERATIONS,
) -> AmdWmmaResult:
    _validate_wmma_execution(
        input_a,
        input_bt,
        input_c,
        n=n,
        timeout=timeout,
        completion_value=completion_value,
        warmups=warmups,
        iterations=iterations,
    )
    gc, nbif = _validated_instances(discovery)
    prepared_bars = setup_pci_bars(session) if bars is None else tuple(bars)
    state = read_amd_state(session, discovery, bars=prepared_bars)
    if state.boot_state is not BootState.AM_PARTIAL_BOOT_CANDIDATE:
        msg = f"AMD queue creation requires a valid partial boot, got {state.boot_state.value}"
        raise AmdQueueStateError(msg)
    health = read_amd_gfx(session, discovery, bars=prepared_bars)
    if health.reset_readiness is not AmdGfxReadiness.READY:
        blockers = ", ".join(blocker.value for blocker in health.reset_blockers)
        msg = f"AMD queue creation is not ready: {blockers}"
        raise AmdQueueStateError(msg)

    # The pin outlives this session unless it is undone, so undo it on every path.
    try:
        set_amd_high_performance(session, discovery, bars=prepared_bars, timeout=timeout)
        kernel = load_hsaco(compile_hip(wmma_kernel_source(n), arch="gfx1200"))
        vmid0 = read_vmid0_state(session, discovery, bars=prepared_bars)
        memory = get_bar0_page_table_memory(session, prepared_bars)
        root_physical_address = vmid0.mm_base & _PHYSICAL_ADDRESS_MASK
        carve_out = plan_amd_scratch_carve_out(
            memory,
            root_physical_address,
            vram_size=discovery.vram_size,
            bar0_size=memory.region.bar.size,
            minimum_size_bytes=_minimum_scratch_size(kernel, n),
        )

        def gc_flush() -> None:
            init_gc_hub(session, discovery, root_physical_address, bars=prepared_bars)
            flush_gc_tlb(session, discovery, bars=prepared_bars, timeout=timeout)

        controller = AmdWmmaController(
            memory,
            carve_out,
            root_physical_address=root_physical_address,
            gc=gc,
            nbif=nbif,
            vram=memory.region,
            doorbell=get_mmio_region(session, prepared_bars, 2),
            mmio=get_mmio_region(session, prepared_bars, 5),
            mc_base=read_mc_base(session, discovery, bars=prepared_bars),
            gc_flush=gc_flush,
            mm_flush=lambda: flush_mm_tlb(
                session,
                discovery,
                bars=prepared_bars,
                timeout=timeout,
            ),
        )
        result = controller.execute(
            kernel,
            input_a,
            input_bt,
            input_c,
            n=n,
            timeout=timeout,
            completion_value=completion_value,
            warmups=warmups,
            iterations=iterations,
        )
    except BaseException:
        with contextlib.suppress(Exception):
            restore_amd_default_clocks(session, discovery, bars=prepared_bars, timeout=timeout)
        raise
    restore_amd_default_clocks(session, discovery, bars=prepared_bars, timeout=timeout)
    return result
