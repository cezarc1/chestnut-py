import math
import struct
from dataclasses import dataclass, field
from time import monotonic
from typing import TYPE_CHECKING, ClassVar

from chestnut_pci.errors import ChestnutError
from chestnut_pci.mmio import MmioRegion, get_mmio_region
from chestnut_pci.pci import setup_pci_bars
from chestnut_runtime.amd_bar_memory import get_bar0_page_table_memory
from chestnut_runtime.amd_compiler import PROGRAM_ENTRY_ALIGNMENT, unsupported_pm4_abi_reason
from chestnut_runtime.amd_discovery import (
    GC_HW_ID,
    NBIF_HW_ID,
    AmdDiscovery,
    IpInstance,
    IpVersion,
)
from chestnut_runtime.amd_gfx import AmdGfxReadiness, read_amd_gfx
from chestnut_runtime.amd_gmc import init_gc_hub, read_mc_base
from chestnut_runtime.amd_mapping import ScratchCarveOut, plan_amd_scratch_carve_out
from chestnut_runtime.amd_mqd import HdpFlush, MqdPlan, QueueAddresses, RegisterWrite, plan_mqd
from chestnut_runtime.amd_page_tables import (
    PAGE_TABLE_SIZE,
    PageTableManager,
    PageTableMemory,
    leaf_size,
)
from chestnut_runtime.amd_pm4 import encode_nop, write_ring
from chestnut_runtime.amd_state import MMHUB_HW_ID, BootState, read_amd_state
from chestnut_runtime.amd_tlb import flush_mm_tlb, read_vmid0_state
from chestnut_runtime.amd_vm import VmLevel, page_index
from chestnut_runtime.memory import TLSFAllocator

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from chestnut_pci.pci import PciBarInfo
    from chestnut_pci.usb_session import PciTransport
    from chestnut_runtime.amd_compiler import AmdKernelImage
    from chestnut_runtime.amd_pm4 import SubmissionPlan

AMD_QUEUE_VIRTUAL_ADDRESS = 0x0000_7100_0000_0000
AMD_QUEUE_RING_SIZE = 1 << 12
AMD_QUEUE_EOP_SIZE = 1 << 12

_GFX1200 = IpVersion(12, 0, 0)
_MMHUB_4_1_0 = IpVersion(4, 1, 0)
_NBIF_6_3_1 = IpVersion(6, 3, 1)
_PHYSICAL_ADDRESS_MASK = 0x0000FFFFFFFFF000
_U32_MAX = 0xFFFFFFFF
_UNIMPLEMENTED_REGISTER = _U32_MAX
_DWORD_SIZE = 4
_POINTER_SIZE = 8
_QUEUE_ALLOCATION_COUNT = 5
_WPTR_OFFSET = 8
_RING_DWORD_COUNT = AMD_QUEUE_RING_SIZE // _DWORD_SIZE
_DEFAULT_TIMEOUT_SECONDS = 1.0
_DEFAULT_COMPLETION_VALUE = 1

_GRBM_GFX_CNTL_OFFSET = 0x900
_GRBM_ME1_PIPE0_QUEUE0_VMID0 = 1 << 2
_CP_HQD_ACTIVE_OFFSET = 0x1FAB
_CP_HQD_DEQUEUE_REQUEST_OFFSET = 0x1FC1
_SPI_COMPUTE_QUEUE_RESET_OFFSET = 0x1F73
_GCVM_L2_PROTECTION_FAULT_CNTL_OFFSET = 5580
_GCVM_L2_PROTECTION_FAULT_STATUS_LO32_OFFSET = 5584
_MMVM_L2_PROTECTION_FAULT_CNTL_OFFSET = 1260
_MMVM_L2_PROTECTION_FAULT_STATUS_LO32_OFFSET = 1264
_SCRATCH_REG6_OFFSET = 8262
_AM_BOOT_VERSION = 0xA000000D
_CLEAR_PROTECTION_FAULT_STATUS_ADDR = 1 << 0
_HDP_REMAP_OFFSET = 301
_HDP_REMAP_SEGMENT = 2
_DEQUEUE_RESET_WAVES = 2
_SPI_RESET = 1
_HQD_ACTIVE = 1


class AmdQueueError(ChestnutError):
    pass


class AmdQueueStateError(AmdQueueError):
    pass


class AmdQueueTimeoutError(AmdQueueError, TimeoutError):
    pass


def not_observed_error(
    label: str, expected: int, timeout: float, value: int
) -> AmdQueueTimeoutError:
    msg = (
        f"AMD {label} 0x{expected:08X} was not observed within "
        f"{timeout:.3f} seconds; last value was 0x{value:08X}"
    )
    return AmdQueueTimeoutError(msg)


@dataclass(frozen=True, slots=True)
class AmdQueueResult:
    addresses: QueueAddresses
    ring_physical_address: int
    pointer_physical_address: int
    eop_physical_address: int
    completion_virtual_address: int
    completion_physical_address: int
    completion_value: int
    wptr: int
    remaining_table_physical_addresses: tuple[int, ...]


@dataclass(slots=True)
class _QueueResources:
    manager: PageTableManager
    mapped_virtual_addresses: list[int] = field(default_factory=list)
    allocations: list[int] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class _QueuePages:
    mqd_physical_address: int
    ring_physical_address: int
    pointer_physical_address: int
    eop_physical_address: int
    completion_physical_address: int

    @property
    def wptr_physical_address(self) -> int:
        return self.pointer_physical_address + _WPTR_OFFSET


@dataclass(frozen=True, slots=True)
class _QueueMapping:
    virtual_address: int
    physical_address: int
    level: VmLevel = VmLevel.PTB
    fragment: int = 0
    page_count: int = 1


def _coalesce_queue_mappings(
    mappings: "Iterable[_QueueMapping]",
) -> list[tuple[int, int, int, VmLevel, bool, int]]:
    runs: list[tuple[int, int, int, VmLevel, bool, int]] = []
    for mapping in mappings:
        if mapping.page_count < 0:
            msg = f"AMD queue mapping page_count must be non-negative, got {mapping.page_count}"
            raise AmdQueueStateError(msg)
        if mapping.page_count == 0:
            continue
        level = mapping.level
        uncached = level is VmLevel.PTB
        fragment = mapping.fragment
        step = leaf_size(level)
        if runs:
            prev_va, prev_pa, prev_count, prev_level, prev_uncached, prev_fragment = runs[-1]
            if (
                prev_level is level
                and prev_uncached is uncached
                and prev_fragment == fragment
                and prev_va + prev_count * step == mapping.virtual_address
                and prev_pa + prev_count * step == mapping.physical_address
            ):
                runs[-1] = (
                    prev_va,
                    prev_pa,
                    prev_count + mapping.page_count,
                    level,
                    uncached,
                    fragment,
                )
                continue
        runs.append(
            (
                mapping.virtual_address,
                mapping.physical_address,
                mapping.page_count,
                level,
                uncached,
                fragment,
            )
        )
    return runs


def _validate_timeout(timeout: float) -> None:
    if not math.isfinite(timeout) or timeout <= 0:
        msg = f"AMD queue timeout must be finite and positive, got {timeout!r}"
        raise AmdQueueStateError(msg)


def _validate_completion_value(completion_value: int) -> None:
    if not 0 < completion_value <= _U32_MAX:
        msg = f"AMD queue completion value must be a nonzero u32, got {completion_value}"
        raise AmdQueueStateError(msg)


def _validated_instances(discovery: AmdDiscovery) -> tuple[IpInstance, IpInstance]:
    if discovery.arch != "gfx1200":
        msg = f"AMD queue creation requires gfx1200, got {discovery.arch or 'unknown'}"
        raise AmdQueueStateError(msg)
    gc = discovery.require(GC_HW_ID)
    nbif = discovery.require(NBIF_HW_ID)
    if gc.version != _GFX1200:
        msg = (
            f"AMD GC version {gc.version.major}.{gc.version.minor}.{gc.version.revision} "
            "does not match required 12.0.0"
        )
        raise AmdQueueStateError(msg)
    if nbif.version != _NBIF_6_3_1:
        msg = (
            f"AMD NBIF version {nbif.version.major}.{nbif.version.minor}."
            f"{nbif.version.revision} does not match required 6.3.1"
        )
        raise AmdQueueStateError(msg)
    return gc, nbif


def _validated_mmhub(discovery: AmdDiscovery) -> IpInstance:
    if discovery.arch != "gfx1200":
        msg = f"AMD MM fault recovery requires gfx1200, got {discovery.arch or 'unknown'}"
        raise AmdQueueStateError(msg)
    gc = discovery.require(GC_HW_ID)
    if gc.version != _GFX1200:
        msg = (
            f"AMD GC version {gc.version.major}.{gc.version.minor}.{gc.version.revision} "
            "does not match required 12.0.0"
        )
        raise AmdQueueStateError(msg)
    mmhub = discovery.require(MMHUB_HW_ID)
    if mmhub.version != _MMHUB_4_1_0:
        msg = (
            f"AMD MMHUB version {mmhub.version.major}.{mmhub.version.minor}."
            f"{mmhub.version.revision} does not match required 4.1.0"
        )
        raise AmdQueueStateError(msg)
    if not mmhub.bases:
        msg = "AMD MM fault recovery requires discovered MMHUB base segment 0"
        raise AmdQueueStateError(msg)
    return mmhub


def _register_offset(ip: IpInstance, offset: int, name: str, *, segment: int = 0) -> int:
    try:
        base = ip.bases[segment]
    except IndexError:
        msg = f"AMD {name} requires discovered {ip.hw_id} base segment {segment}"
        raise AmdQueueStateError(msg) from None
    return (base + offset) * _DWORD_SIZE


class AmdQueueController:
    ring_size: ClassVar[int] = AMD_QUEUE_RING_SIZE

    def __init__(  # noqa: PLR0913
        self,
        memory: PageTableMemory,
        carve_out: ScratchCarveOut,
        *,
        root_physical_address: int,
        gc: IpInstance,
        nbif: IpInstance,
        vram: MmioRegion,
        doorbell: MmioRegion,
        mmio: MmioRegion,
        mm_flush: "Callable[[], None]",
        mc_base: int = 0,
        gc_flush: "Callable[[], None] | None" = None,
        virtual_address: int = AMD_QUEUE_VIRTUAL_ADDRESS,
        allocator: TLSFAllocator | None = None,
    ) -> None:
        selected = carve_out.selected_free_range
        self._allocator = (
            TLSFAllocator(
                selected.size,
                base=selected.physical_address,
                block_size=PAGE_TABLE_SIZE,
            )
            if allocator is None
            else allocator
        )
        if (
            self._allocator.base != selected.physical_address
            or self._allocator.size != selected.size
        ):
            msg = "AMD queue allocator does not match the selected proven carve-out"
            raise AmdQueueStateError(msg)
        root_end = root_physical_address + PAGE_TABLE_SIZE
        allocator_end = self._allocator.base + self._allocator.size
        if root_physical_address < allocator_end and self._allocator.base < root_end:
            msg = "VMID0 root table overlaps the queue physical allocator"
            raise AmdQueueStateError(msg)

        self._memory = memory
        self._root_physical_address = root_physical_address
        self._gc = gc
        self._nbif = nbif
        self._vram = vram
        self._doorbell = doorbell
        self._mmio = mmio
        self._mm_flush = mm_flush
        self._mc_base = mc_base
        self._gc_flush = gc_flush
        self._virtual_address = virtual_address
        self._active = False
        self._started = False

    def _flush(self) -> None:
        if self._gc_flush is not None:
            self._gc_flush()
        self._mm_flush()

    def _flush_hdp(self) -> None:
        hdp_remap = self._mmio.read_u32(
            _register_offset(
                self._nbif,
                _HDP_REMAP_OFFSET,
                "BIF_BX0_REMAP_HDP_MEM_FLUSH_CNTL",
                segment=_HDP_REMAP_SEGMENT,
            )
        )
        if hdp_remap in (0, _UNIMPLEMENTED_REGISTER):
            msg = f"AMD HDP remap returned invalid flush address 0x{hdp_remap:08X}"
            raise AmdQueueStateError(msg)
        self._mmio.write_u32(hdp_remap & ~0x3, 0)

    def _activate(self, plan: MqdPlan) -> None:
        for operation in plan.operations:
            if isinstance(operation, HdpFlush):
                self._flush_hdp()
                continue
            if not isinstance(operation, RegisterWrite):
                msg = f"Unsupported MQD operation {operation!r}"
                raise AmdQueueStateError(msg)
            if operation.name == "CP_HQD_ACTIVE" and operation.value & _HQD_ACTIVE:
                self._active = True
            self._mmio.write_u32(
                _register_offset(
                    self._gc,
                    operation.offset,
                    operation.name,
                    segment=operation.base_index,
                ),
                operation.value,
            )

    def _read_active(self, offset: int) -> int:
        value = self._mmio.read_u32(offset)
        if value == _UNIMPLEMENTED_REGISTER:
            msg = f"AMD CP_HQD_ACTIVE at BAR5 offset 0x{offset:X} returned 0xFFFFFFFF"
            raise AmdQueueStateError(msg)
        return value

    def _deactivate(self, timeout: float) -> None:
        grbm_offset = _register_offset(
            self._gc,
            _GRBM_GFX_CNTL_OFFSET,
            "GRBM_GFX_CNTL",
            segment=1,
        )
        active_offset = _register_offset(self._gc, _CP_HQD_ACTIVE_OFFSET, "CP_HQD_ACTIVE")
        self._mmio.write_u32(grbm_offset, _GRBM_ME1_PIPE0_QUEUE0_VMID0)
        try:
            if self._read_active(active_offset) & _HQD_ACTIVE:
                self._mmio.write_u32(
                    _register_offset(
                        self._gc,
                        _CP_HQD_DEQUEUE_REQUEST_OFFSET,
                        "CP_HQD_DEQUEUE_REQUEST",
                    ),
                    _DEQUEUE_RESET_WAVES,
                )
                self._mmio.write_u32(
                    _register_offset(
                        self._gc,
                        _SPI_COMPUTE_QUEUE_RESET_OFFSET,
                        "SPI_COMPUTE_QUEUE_RESET",
                    ),
                    _SPI_RESET,
                )
                deadline = monotonic() + timeout
                while self._read_active(active_offset) & _HQD_ACTIVE:
                    if monotonic() >= deadline:
                        msg = f"AMD queue did not deactivate within {timeout:.3f} seconds"
                        raise AmdQueueTimeoutError(msg)
        finally:
            self._mmio.write_u32(grbm_offset, 0)
        self._active = False

    def _submit_nop(
        self, ring_physical_address: int, wptr_physical_address: int, plan: MqdPlan
    ) -> int:
        commands = encode_nop(
            completion_address=self._completion_virtual_address,
            completion_value=self._completion_value,
        )
        submission = write_ring(commands, ring_dwords=self.ring_size // _DWORD_SIZE, wptr=0)
        return self._write_submission(
            submission,
            ring_physical_address,
            wptr_physical_address,
            plan.doorbell_bar2_byte_offset,
        )

    def _write_submission(
        self,
        submission: "SubmissionPlan",
        ring_physical_address: int,
        wptr_physical_address: int,
        doorbell_bar2_byte_offset: int,
    ) -> int:
        for ring_write in submission.ring_writes:
            data = struct.pack(f"<{len(ring_write.words)}I", *ring_write.words)
            self._vram.write(
                ring_physical_address + ring_write.offset * _DWORD_SIZE,
                data,
            )
        self._vram.write(
            wptr_physical_address,
            submission.wptr.to_bytes(_POINTER_SIZE, "little"),
        )
        self._doorbell.write(
            doorbell_bar2_byte_offset,
            submission.doorbell_value.to_bytes(_POINTER_SIZE, "little"),
        )
        return submission.wptr

    def _poll_value(
        self, physical_address: int, expected: int, timeout: float, *, label: str
    ) -> None:
        deadline = monotonic() + timeout
        while True:
            value = self._vram.read_u32(physical_address)
            if value == expected:
                return
            if monotonic() >= deadline:
                raise not_observed_error(label, expected, timeout, value)

    @staticmethod
    def _validate_kernel_abi(kernel: "AmdKernelImage", *, label: str) -> None:
        if not kernel.image or len(kernel.image) % _DWORD_SIZE:
            msg = f"AMD {label} kernel image must be nonempty and dword aligned"
            raise AmdQueueStateError(msg)
        if not 0 <= kernel.entry_point < len(kernel.image):
            msg = f"AMD {label} entry point {kernel.entry_point} is outside the kernel image"
            raise AmdQueueStateError(msg)
        if kernel.entry_point % PROGRAM_ENTRY_ALIGNMENT != 0:
            msg = (
                f"AMD {label} entry point 0x{kernel.entry_point:X} must be aligned to "
                f"{PROGRAM_ENTRY_ALIGNMENT} bytes"
            )
            raise AmdQueueStateError(msg)
        if kernel.private_segment_size or kernel.enable_private_segment_sgpr:
            msg = f"AMD {label} execution does not support a scratch private segment"
            raise AmdQueueStateError(msg)
        if kernel.enable_dispatch_ptr:
            msg = f"AMD {label} execution does not support a dispatch pointer"
            raise AmdQueueStateError(msg)
        if not kernel.wave32:
            msg = f"AMD {label} execution requires a wave32 kernel"
            raise AmdQueueStateError(msg)
        abi_reason = unsupported_pm4_abi_reason(
            kernel,
            check_trap_present=True,
        )
        if abi_reason is not None:
            msg = f"AMD {label} {abi_reason}"
            raise AmdQueueStateError(msg)

    @staticmethod
    def _validate_kernel(
        kernel: "AmdKernelImage",
        *,
        label: str,
        min_kernarg: int,
        lds_bytes: int | None = None,
        max_lds_bytes: int | None = None,
    ) -> None:
        AmdQueueController._validate_kernel_abi(kernel, label=label)
        if lds_bytes is not None and kernel.group_segment_size != lds_bytes:
            msg = f"AMD {label} kernel must use exactly {lds_bytes} bytes of LDS"
            raise AmdQueueStateError(msg)
        if max_lds_bytes is not None and kernel.group_segment_size > max_lds_bytes:
            msg = (
                f"AMD {label} kernel LDS ({kernel.group_segment_size} bytes) "
                f"exceeds {max_lds_bytes}"
            )
            raise AmdQueueStateError(msg)
        if not min_kernarg <= kernel.kernarg_segment_size <= PAGE_TABLE_SIZE:
            msg = (
                f"AMD {label} kernarg size {kernel.kernarg_segment_size} must be in "
                f"[{min_kernarg}, {PAGE_TABLE_SIZE}]"
            )
            raise AmdQueueStateError(msg)
        if kernel.kernarg_segment_size % _DWORD_SIZE:
            msg = f"AMD {label} kernarg size must be dword aligned"
            raise AmdQueueStateError(msg)

    @property
    def _completion_virtual_address(self) -> int:
        return self._virtual_address + self.ring_size + 2 * PAGE_TABLE_SIZE

    @property
    def _queue_end_virtual_address(self) -> int:
        return self._virtual_address + self.ring_size + 3 * PAGE_TABLE_SIZE

    def _new_resources(self) -> _QueueResources:
        manager = PageTableManager(
            self._memory,
            self._allocator,
            flush=self._flush,
            root_physical_address=self._root_physical_address,
        )
        root_index = page_index(self._virtual_address, VmLevel.ROOT)
        if self._memory.read_entry(self._root_physical_address, root_index):
            msg = (
                f"Queue virtual address 0x{self._virtual_address:X} "
                "does not have a fresh root entry"
            )
            raise AmdQueueStateError(msg)
        return _QueueResources(manager)

    def _begin(self) -> _QueueResources:
        if self._started:
            msg = "AMD queue controller is single-use"
            raise AmdQueueStateError(msg)
        self._started = True
        return self._new_resources()

    def _allocate(self, resources: _QueueResources, size: int, align: int) -> int:
        physical_address = self._allocator.alloc(size, align=align)
        resources.allocations.append(physical_address)
        return physical_address

    def _allocate_queue_pages(self, resources: _QueueResources) -> _QueuePages:
        return _QueuePages(
            *(
                self._allocate(resources, size, PAGE_TABLE_SIZE)
                for size in (
                    PAGE_TABLE_SIZE,
                    self.ring_size,
                    PAGE_TABLE_SIZE,
                    PAGE_TABLE_SIZE,
                    PAGE_TABLE_SIZE,
                )
            )
        )

    def _queue_addresses(self, pages: _QueuePages) -> QueueAddresses:
        pointer_virtual = self._virtual_address + self.ring_size
        return QueueAddresses(
            mqd_mc_address=self._mc_base + pages.mqd_physical_address,
            ring_virtual_address=self._virtual_address,
            rptr_virtual_address=pointer_virtual,
            wptr_virtual_address=pointer_virtual + _WPTR_OFFSET,
            eop_virtual_address=pointer_virtual + PAGE_TABLE_SIZE,
        )

    def _open_queue(
        self,
        resources: _QueueResources,
        pages: _QueuePages,
        *,
        extra_mappings: "Iterable[_QueueMapping]" = (),
        uploads: "Iterable[tuple[int, bytes]]" = (),
    ) -> MqdPlan:
        pointer_virtual = self._virtual_address + self.ring_size
        queue_mappings = (
            _QueueMapping(
                self._virtual_address,
                pages.ring_physical_address,
                page_count=self.ring_size // PAGE_TABLE_SIZE,
            ),
            _QueueMapping(pointer_virtual, pages.pointer_physical_address),
            _QueueMapping(pointer_virtual + PAGE_TABLE_SIZE, pages.eop_physical_address),
            _QueueMapping(self._completion_virtual_address, pages.completion_physical_address),
        )
        for run_va, run_pa, run_count, level, uncached, fragment in _coalesce_queue_mappings(
            (*queue_mappings, *extra_mappings)
        ):
            if run_count == 1:
                resources.manager.map_page(
                    run_va,
                    run_pa,
                    level,
                    uncached=uncached,
                    fragment=fragment,
                )
                resources.mapped_virtual_addresses.append(run_va)
            else:
                step = leaf_size(level)
                resources.manager.map_pages(
                    run_va,
                    run_pa,
                    run_count,
                    level,
                    uncached=uncached,
                    fragment=fragment,
                )
                resources.mapped_virtual_addresses.extend(
                    run_va + index * step for index in range(run_count)
                )
        self._flush()

        self._vram.write(pages.pointer_physical_address, bytes(2 * _POINTER_SIZE))
        self._vram.write_u32(pages.completion_physical_address, 0)
        for physical_address, data in uploads:
            self._vram.write(physical_address, data)
        plan = plan_mqd(
            self._queue_addresses(pages),
            ring_size=self.ring_size,
            eop_size=AMD_QUEUE_EOP_SIZE,
        )
        self._vram.write(pages.mqd_physical_address, plan.mqd)
        self._activate(plan)
        return plan

    def _release(self, resources: _QueueResources) -> None:
        for virtual_address in reversed(resources.mapped_virtual_addresses):
            resources.manager.unmap(virtual_address)
        for physical_address in reversed(resources.allocations):
            self._allocator.free(physical_address)

    def _teardown(self, resources: _QueueResources, timeout: float) -> None:
        # Leave potentially live GPU memory mapped and allocated if HQD deactivation fails.
        if self._active:
            self._deactivate(timeout)
        if not self._active:
            self._release(resources)

    def run(
        self, *, timeout: float = _DEFAULT_TIMEOUT_SECONDS, completion_value: int = 1
    ) -> AmdQueueResult:
        _validate_timeout(timeout)
        _validate_completion_value(completion_value)
        resources = self._begin()
        self._completion_value = completion_value
        try:
            pages = self._allocate_queue_pages(resources)
            plan = self._open_queue(resources, pages)
            wptr = self._submit_nop(pages.ring_physical_address, pages.wptr_physical_address, plan)
            self._poll_value(
                pages.completion_physical_address,
                completion_value,
                timeout,
                label="PM4 NOP completion",
            )
        finally:
            self._teardown(resources, timeout)

        return AmdQueueResult(
            addresses=self._queue_addresses(pages),
            ring_physical_address=pages.ring_physical_address,
            pointer_physical_address=pages.pointer_physical_address,
            eop_physical_address=pages.eop_physical_address,
            completion_virtual_address=self._completion_virtual_address,
            completion_physical_address=pages.completion_physical_address,
            completion_value=completion_value,
            wptr=wptr,
            remaining_table_physical_addresses=resources.manager.table_physical_addresses,
        )


def _read_fault_register(
    mmio: MmioRegion,
    ip: IpInstance,
    offset: int,
    name: str,
) -> int:
    byte_offset = _register_offset(ip, offset, name)
    value = mmio.read_u32(byte_offset)
    if value == _UNIMPLEMENTED_REGISTER:
        msg = f"AMD {name} at BAR5 offset 0x{byte_offset:X} returned 0xFFFFFFFF"
        raise AmdQueueStateError(msg)
    return value


def clear_amd_gc_protection_fault(
    session: "PciTransport",
    discovery: AmdDiscovery,
    *,
    bars: "Iterable[PciBarInfo] | None" = None,
) -> None:
    gc, _ = _validated_instances(discovery)
    prepared_bars = setup_pci_bars(session) if bars is None else tuple(bars)
    health = read_amd_gfx(session, discovery, bars=prepared_bars)
    if health.hqd_active:
        msg = "AMD GC fault recovery requires the selected HQD to be inactive"
        raise AmdQueueStateError(msg)
    if health.cp_status != 0:
        msg = f"AMD GC fault recovery requires idle CP state, got CP_STAT=0x{health.cp_status:08X}"
        raise AmdQueueStateError(msg)

    mmio = get_mmio_region(session, prepared_bars, 5)
    fault_status = _read_fault_register(
        mmio,
        gc,
        _GCVM_L2_PROTECTION_FAULT_STATUS_LO32_OFFSET,
        "GCVM_L2_PROTECTION_FAULT_STATUS_LO32",
    )
    if fault_status == 0:
        msg = "AMD GC fault recovery requires a known nonzero GC protection fault"
        raise AmdQueueStateError(msg)
    control = _read_fault_register(
        mmio,
        gc,
        _GCVM_L2_PROTECTION_FAULT_CNTL_OFFSET,
        "GCVM_L2_PROTECTION_FAULT_CNTL",
    )
    mmio.write_u32(
        _register_offset(
            gc,
            _GCVM_L2_PROTECTION_FAULT_CNTL_OFFSET,
            "GCVM_L2_PROTECTION_FAULT_CNTL",
        ),
        control | _CLEAR_PROTECTION_FAULT_STATUS_ADDR,
    )
    remaining = _read_fault_register(
        mmio,
        gc,
        _GCVM_L2_PROTECTION_FAULT_STATUS_LO32_OFFSET,
        "GCVM_L2_PROTECTION_FAULT_STATUS_LO32",
    )
    if remaining != 0:
        msg = f"AMD GC protection fault did not clear; status remains 0x{remaining:08X}"
        raise AmdQueueStateError(msg)


def clear_amd_mm_protection_fault(
    session: "PciTransport",
    discovery: AmdDiscovery,
    *,
    bars: "Iterable[PciBarInfo] | None" = None,
) -> None:
    mmhub = _validated_mmhub(discovery)
    prepared_bars = setup_pci_bars(session) if bars is None else tuple(bars)
    health = read_amd_gfx(session, discovery, bars=prepared_bars)
    if health.hqd_active:
        msg = "AMD MM fault recovery requires the selected HQD to be inactive"
        raise AmdQueueStateError(msg)
    if health.cp_status != 0:
        msg = f"AMD MM fault recovery requires idle CP state, got CP_STAT=0x{health.cp_status:08X}"
        raise AmdQueueStateError(msg)

    mmio = get_mmio_region(session, prepared_bars, 5)
    fault_status = _read_fault_register(
        mmio,
        mmhub,
        _MMVM_L2_PROTECTION_FAULT_STATUS_LO32_OFFSET,
        "MMVM_L2_PROTECTION_FAULT_STATUS_LO32",
    )
    if fault_status == 0:
        msg = "AMD MM fault recovery requires a known nonzero MM protection fault"
        raise AmdQueueStateError(msg)
    control = _read_fault_register(
        mmio,
        mmhub,
        _MMVM_L2_PROTECTION_FAULT_CNTL_OFFSET,
        "MMVM_L2_PROTECTION_FAULT_CNTL",
    )
    mmio.write_u32(
        _register_offset(
            mmhub,
            _MMVM_L2_PROTECTION_FAULT_CNTL_OFFSET,
            "MMVM_L2_PROTECTION_FAULT_CNTL",
        ),
        control | _CLEAR_PROTECTION_FAULT_STATUS_ADDR,
    )
    remaining = _read_fault_register(
        mmio,
        mmhub,
        _MMVM_L2_PROTECTION_FAULT_STATUS_LO32_OFFSET,
        "MMVM_L2_PROTECTION_FAULT_STATUS_LO32",
    )
    if remaining != 0:
        msg = f"AMD MM protection fault did not clear; status remains 0x{remaining:08X}"
        raise AmdQueueStateError(msg)


def finalize_amd_state(
    session: "PciTransport",
    discovery: AmdDiscovery,
    *,
    bars: "Iterable[PciBarInfo] | None" = None,
) -> None:
    gc, _ = _validated_instances(discovery)
    prepared_bars = setup_pci_bars(session) if bars is None else tuple(bars)
    state = read_amd_state(session, discovery, bars=prepared_bars)
    if state.cp_status != 0:
        msg = f"AMD state finalization requires idle CP state, got CP_STAT=0x{state.cp_status:08X}"
        raise AmdQueueStateError(msg)
    if state.gc_protection_fault_status != 0 or state.mm_protection_fault_status != 0:
        msg = (
            "AMD state finalization requires zero GC and MM protection faults, got "
            f"GC=0x{state.gc_protection_fault_status:08X}, "
            f"MM=0x{state.mm_protection_fault_status:08X}"
        )
        raise AmdQueueStateError(msg)
    if state.scratch_reg7 != _AM_BOOT_VERSION:
        msg = (
            f"AMD state finalization requires AM marker 0x{_AM_BOOT_VERSION:08X}, "
            f"got 0x{state.scratch_reg7:08X}"
        )
        raise AmdQueueStateError(msg)
    if state.scratch_reg6 == 0:
        msg = "AMD state finalization requires nonzero SCRATCH_REG6"
        raise AmdQueueStateError(msg)
    health = read_amd_gfx(session, discovery, bars=prepared_bars)
    if health.hqd_active:
        msg = "AMD state finalization requires the selected HQD to be inactive"
        raise AmdQueueStateError(msg)

    mmio = get_mmio_region(session, prepared_bars, 5)
    mmio.write_u32(
        _register_offset(gc, _SCRATCH_REG6_OFFSET, "SCRATCH_REG6", segment=1),
        0,
    )
    finalized = read_amd_state(session, discovery, bars=prepared_bars)
    if finalized.boot_state is not BootState.AM_PARTIAL_BOOT_CANDIDATE:
        msg = f"AMD state finalization did not reach partial boot, got {finalized.boot_state.value}"
        raise AmdQueueStateError(msg)


def run_amd_nop_queue(
    session: "PciTransport",
    discovery: AmdDiscovery,
    *,
    bars: "Iterable[PciBarInfo] | None" = None,
    timeout: float = _DEFAULT_TIMEOUT_SECONDS,
    completion_value: int = _DEFAULT_COMPLETION_VALUE,
) -> AmdQueueResult:
    _validate_timeout(timeout)
    _validate_completion_value(completion_value)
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

    vmid0 = read_vmid0_state(session, discovery, bars=prepared_bars)
    memory = get_bar0_page_table_memory(session, prepared_bars)
    root_physical_address = vmid0.mm_base & _PHYSICAL_ADDRESS_MASK
    carve_out = plan_amd_scratch_carve_out(
        memory,
        root_physical_address,
        vram_size=discovery.vram_size,
        bar0_size=memory.region.bar.size,
    )
    controller = AmdQueueController(
        memory,
        carve_out,
        root_physical_address=root_physical_address,
        gc=gc,
        nbif=nbif,
        vram=memory.region,
        doorbell=get_mmio_region(session, prepared_bars, 2),
        mmio=get_mmio_region(session, prepared_bars, 5),
        mc_base=read_mc_base(session, discovery, bars=prepared_bars),
        gc_flush=lambda: init_gc_hub(
            session,
            discovery,
            root_physical_address,
            bars=prepared_bars,
        ),
        mm_flush=lambda: flush_mm_tlb(
            session,
            discovery,
            bars=prepared_bars,
            timeout=timeout,
        ),
    )
    return controller.run(timeout=timeout, completion_value=completion_value)
