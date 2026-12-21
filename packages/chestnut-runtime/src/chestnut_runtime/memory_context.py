import atexit
import bisect
import contextlib
import json
import math
import os
import threading
import time
import warnings
from dataclasses import dataclass, replace
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Concatenate, ParamSpec, Self, TypeVar
from weakref import WeakSet

from chestnut_pci.mmio import BarMemory, MmioRegion, get_mmio_region
from chestnut_pci.pci import (
    PciBarInfo,
    PciBdf,
    PciCapabilityError,
    PciEndpoint,
    PciLinkHealth,
    open_pci_endpoint,
    setup_pci_bars,
)
from chestnut_pci.telemetry import (
    SlotState,
    clear_pci_aer_errors,
    read_chestnut_dock_telemetry,
    scan_pci_fabric,
)
from chestnut_pci.usb import discover_usb_devices
from chestnut_pci.usb_session import (
    Asm24BulkDma,
    PcieCompletionError,
    PcieLinkError,
    PcieRequestError,
    PciTransport,
    ReadableBuffer,
    WritableBuffer,
    _open_byte_view,
    open_usb_session,
)
from chestnut_runtime.amd_bar_memory import get_bar0_page_table_memory
from chestnut_runtime.amd_boot import cold_boot_amd
from chestnut_runtime.amd_compiler import CompileError
from chestnut_runtime.amd_custom import (
    AMD_CUSTOM_MAX_IMAGE_BYTES,
    AmdCustomLaunchSpec,
    validate_custom_launch_spec,
)
from chestnut_runtime.amd_discovery import GC_HW_ID, AmdDiscoveryError, discover_amd
from chestnut_runtime.amd_gemv import (
    AmdGemvSpec,
    gemv_kernel,
    gemv_output_dtype,
    validate_gemv_spec,
)
from chestnut_runtime.amd_generic import (
    AmdGenericOperand,
    AmdGenericOperation,
    AmdGenericSpec,
    coalesce_generic_spec,
    generic_kernel,
    generic_signature,
    validate_generic_spec,
)
from chestnut_runtime.amd_gfx import AmdGfxReadiness, read_amd_gfx
from chestnut_runtime.amd_gmc import init_gc_hub, read_mc_base
from chestnut_runtime.amd_im2col import (
    AmdIm2ColAnySpec,
    im2col_kernel,
    im2col_signature,
    validate_im2col_spec,
)
from chestnut_runtime.amd_mapping import plan_amd_scratch_carve_out
from chestnut_runtime.amd_matmul import (
    AmdFp32MatmulSpec,
    AmdMatmulOperand,
    AmdWmmaMatmulSpec,
    fp32_matmul_kernel,
    validate_fp32_matmul_spec,
    validate_wmma_matmul_spec,
    wmma_matmul_kernel,
    wmma_output_dtype,
)
from chestnut_runtime.amd_page_tables import PAGE_TABLE_SIZE, PageTableManager
from chestnut_runtime.amd_persistent_vector import AmdPersistentVectorController
from chestnut_runtime.amd_queue import (
    AmdQueueStateError,
    AmdQueueTimeoutError,
    _validated_instances,
)
from chestnut_runtime.amd_recovery import (
    CHESTNUT_OWNED_ROOT_INDICES,
    CHESTNUT_SCRATCH5_MAGIC,
    recover_amd_device,
)
from chestnut_runtime.amd_reduce import (
    AmdReduceOperation,
    AmdReduceSpec,
    coalesce_reduce_spec,
    reduce_kernel,
    reduce_signature,
    validate_reduce_spec,
)
from chestnut_runtime.amd_rows_matmul import (
    AmdRowsMatmulSpec,
    rows_matmul_kernel,
    rows_matmul_output_dtype,
    validate_rows_matmul_spec,
)
from chestnut_runtime.amd_scan import (
    AmdCompactSpec,
    AmdScanOperation,
    AmdScanSpec,
    coalesce_scan_spec,
    compact_kernel,
    compact_signature,
    scan_kernel,
    scan_signature,
    validate_compact_spec,
    validate_scan_spec,
)
from chestnut_runtime.amd_scatter import (
    AmdScatterSpec,
    scatter_kernel,
    scatter_signature,
    validate_scatter_spec,
)
from chestnut_runtime.amd_sdma import (
    AMD_SDMA_MIN_TRANSFER_BYTES,
    AmdSdmaController,
    AmdSdmaStateError,
    validate_sdma_instances,
)
from chestnut_runtime.amd_smu import (
    AmdSmuClockFrequency,
    AmdSmuError,
    AmdSmuMetricsReader,
    AmdSmuUnsupportedInterfaceError,
    restore_amd_default_clocks,
    set_amd_high_performance,
)
from chestnut_runtime.amd_sort import (
    AmdSortOperation,
    AmdSortSpec,
    coalesce_sort_spec,
    sort_kernel,
    validate_sort_spec,
)
from chestnut_runtime.amd_state import AmdStateError, BootState, read_amd_state
from chestnut_runtime.amd_tlb import (
    AmdTlbStateError,
    Vmid0State,
    flush_gc_tlb,
    flush_mm_tlb,
    read_vmid0_state,
)
from chestnut_runtime.amd_vector import (
    AmdConvSpec,
    AmdElementwiseDType,
    AmdElementwiseOperation,
    AmdMatmulSpec,
    AmdRandomSpec,
    _elementwise_operands,
    _implied_element_count,
    run_amd_elementwise,
)
from chestnut_runtime.amd_vm import VmLevel, page_index
from chestnut_runtime.device_lock import DeviceLock
from chestnut_runtime.errors import MemoryContextError
from chestnut_runtime.gpu_telemetry import DeviceTelemetry, amd_smu_to_gpu_telemetry
from chestnut_runtime.memory import OutOfMemoryError, TLSFAllocator
from chestnut_runtime.smi_snapshot import SnapshotSource
from chestnut_runtime.stream_graph import StreamGraph, StreamGraphState
from chestnut_runtime.stream_options import StreamOptions
from chestnut_runtime.stream_stats import StreamCounters, SyncReason, wrap_counting_session
from chestnut_runtime.stream_trace import AmdStreamFaultReport, StreamTrace, current_label
from chestnut_runtime.supported_card import refuse_unsupported_card
from chestnut_runtime.telemetry_publisher import TelemetryPublisher

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable
    from types import TracebackType

    from chestnut_pci.telemetry import ChestnutDockTelemetry, PciFabricLayout
    from chestnut_pci.usb import UsbDeviceInfo
    from chestnut_runtime.amd_discovery import AmdDiscovery
    from chestnut_runtime.gpu_telemetry import GpuTelemetry

_LARGE_PAGE_SIZE = 1 << 21
_LARGE_PAGE_FRAGMENT = 9
_ROOT_ENTRY_VA_SIZE = 1 << 39
_VIRTUAL_ADDRESS_BASE = 0x0000_7000_0000_0000
_PHYSICAL_ADDRESS_MASK = 0x0000FFFFFFFFF000
_DWORD_SIZE = 4
_SDMA_H2D_MIN_TIMEOUT_SECONDS = 10.0
_SDMA_D2H_MIN_TIMEOUT_SECONDS = 30.0
_MIN_OPEN_RECOVERY_TIMEOUT_SECONDS = 10.0
# The SMU answers a telemetry message in about a millisecond.
_TELEMETRY_SMU_TIMEOUT_SECONDS = 1.0
_SCRATCH_REG5_SEG = 1
_SCRATCH_REG5_OFF = 8261
_UNIMPLEMENTED_REGISTER = 0xFFFF_FFFF
_live_contexts: "WeakSet[MemoryContext]" = WeakSet()
_live_contexts_lock = threading.RLock()
# Raised before any device access; anything else may have touched the queue.
_PRE_EXECUTION_ERRORS = (CompileError, TypeError, ValueError)


class StreamTimeoutError(AmdQueueTimeoutError):
    def __init__(self, report: AmdStreamFaultReport, detail: str) -> None:
        self.report = report
        pending = report.snapshot.pending_launch
        where = (
            f"launch {pending.timeline_value} ({pending.label}, {pending.kernel} {pending.sizes})"
            if pending is not None
            else f"the launch after {report.snapshot.last_completed_value}"
        )
        super().__init__(f"{detail}; stuck at {where}")


class MemoryContextDeviceNotFoundError(MemoryContextError):
    pass


class MemoryContextClosedError(MemoryContextError):
    def __init__(self) -> None:
        super().__init__("GPU memory context is closed")


class MemoryContextForkedError(MemoryContextError):
    def __init__(self) -> None:
        super().__init__(
            "GPU memory context was opened by another process and cannot be used after fork"
        )


class MemoryContextPoisonedError(MemoryContextError):
    def __init__(self) -> None:
        super().__init__(
            "GPU memory context is quarantined after a mapping cleanup or TLB flush failure"
        )


class MemoryContextFlushError(MemoryContextError):
    pass


class StreamVerifyError(MemoryContextError):
    def __init__(self, label: str, first_mismatch_index: int) -> None:
        self.label = label
        self.first_mismatch_index = first_mismatch_index
        super().__init__(
            f"stream result of {label} differs from its serialized re-run at element "
            f"{first_mismatch_index}"
        )


class StreamCaptureError(MemoryContextError):
    pass


class StreamGraphIndexError(MemoryContextError, IndexError):
    pass


class MemoryContextCleanupError(MemoryContextError):
    pass


class MemoryContextCloseError(MemoryContextError):
    def __init__(self, errors: tuple[Exception, ...]) -> None:
        if not errors:
            msg = "MemoryContextCloseError requires at least one failure"
            raise ValueError(msg)
        self.errors = errors
        super().__init__(f"GPU memory context close encountered {len(errors)} failure(s)")


class MemoryContextLiveAllocationsError(MemoryContextError):
    def __init__(self, allocation_count: int) -> None:
        self.allocation_count = allocation_count
        super().__init__(
            f"Cannot close GPU memory context with {allocation_count} live allocation(s); "
            "release all device tensors first"
        )


class AllocationNotFoundError(MemoryContextError, LookupError):
    def __init__(self, virtual_address: int) -> None:
        self.virtual_address = virtual_address
        super().__init__(f"Virtual address 0x{virtual_address:X} is not a live allocation base")


class MemoryAccessBoundsError(MemoryContextError, ValueError):
    def __init__(self, virtual_address: int, size: int, allocation_size: int) -> None:
        self.virtual_address = virtual_address
        self.size = size
        self.allocation_size = allocation_size
        super().__init__(
            f"Transfer at 0x{virtual_address:X} with size {size} exceeds "
            f"allocation size {allocation_size}"
        )


_SYNC_CALLS = {
    SyncReason.HOST_READ: "a host read (.cpu(), .item(), or a device-to-host copy)",
    SyncReason.HOST_WRITE: "a host write (copying CPU data into a device tensor)",
    SyncReason.EXPLICIT: "synchronize",
    SyncReason.MAPPING_CHANGE: "empty_cache",
}


@dataclass(frozen=True, slots=True)
class _Allocation:
    virtual_address: int
    physical_address: int
    requested_size: int
    mapped_size: int
    level: VmLevel


_P = ParamSpec("_P")
_Return = TypeVar("_Return")
_Spec = TypeVar("_Spec", AmdMatmulSpec, AmdConvSpec)


def _synchronized(
    method: "Callable[Concatenate[MemoryContext, _P], _Return]",
) -> "Callable[Concatenate[MemoryContext, _P], _Return]":
    @wraps(method)
    def synchronized(self: "MemoryContext", *args: _P.args, **kwargs: _P.kwargs) -> _Return:
        with self._lock:
            return method(self, *args, **kwargs)

    return synchronized


def _validated(spec: _Spec) -> _Spec:
    spec.validate()
    return spec


def _scratch_reg5_byte_offset(discovery: "AmdDiscovery") -> int:
    gc = discovery.require(GC_HW_ID)
    try:
        base = gc.bases[_SCRATCH_REG5_SEG]
    except IndexError:
        msg = f"AMD SCRATCH_REG5 requires discovered {GC_HW_ID} base segment {_SCRATCH_REG5_SEG}"
        raise MemoryContextError(msg) from None
    return (base + _SCRATCH_REG5_OFF) * 4


def _read_scratch_reg5(
    session: "PciTransport",
    discovery: "AmdDiscovery",
    bars: "tuple[PciBarInfo, ...]",
) -> int:
    mmio = get_mmio_region(session, bars, 5)
    byte_offset = _scratch_reg5_byte_offset(discovery)
    value = mmio.read_u32(byte_offset)
    if value == _UNIMPLEMENTED_REGISTER:
        msg = (
            f"AMD SCRATCH_REG5 read at BAR5 byte offset 0x{byte_offset:X} "
            "returned dead value 0xFFFFFFFF"
        )
        raise MemoryContextError(msg)
    return value


def _write_scratch_reg5(
    session: "PciTransport",
    discovery: "AmdDiscovery",
    bars: "tuple[PciBarInfo, ...]",
    value: int,
) -> None:
    mmio = get_mmio_region(session, bars, 5)
    mmio.write_u32(_scratch_reg5_byte_offset(discovery), value)


def _recover_on_open_if_needed(  # noqa: PLR0913
    session: "PciTransport",
    discovery: "AmdDiscovery",
    *,
    bars: "tuple[PciBarInfo, ...]",
    lock: DeviceLock,
    location: str,
    timeout: float,
    auto_recover: bool,
) -> bool:
    amd_state = read_amd_state(session, discovery, bars=bars)
    any_owned_root_nonzero = False
    if amd_state.boot_state is not BootState.UNKNOWN:
        vmid0 = read_vmid0_state(session, discovery, bars=bars)
        root_pa = vmid0.mm_base & _PHYSICAL_ADDRESS_MASK
        pt_mem = get_bar0_page_table_memory(session, bars)
        any_owned_root_nonzero = any(
            pt_mem.read_entry(root_pa, index) != 0 for index in CHESTNUT_OWNED_ROOT_INDICES
        )
    needs_recovery = (
        lock.was_dirty
        or amd_state.boot_state is BootState.AM_DIRTY
        or amd_state.scratch_reg5 == CHESTNUT_SCRATCH5_MAGIC
        or any_owned_root_nonzero
    )
    if not needs_recovery:
        return False
    if not auto_recover:
        msg = (
            f"Chestnut device at {location} requires recovery before opening "
            f"(lock_dirty={lock.was_dirty}, boot_state={amd_state.boot_state.value}, "
            f"scratch_reg5=0x{amd_state.scratch_reg5:08X}, "
            f"owned_roots_dirty={any_owned_root_nonzero}); "
            "run `recover_device()` or `chestnut-doctor --recover`."
        )
        raise MemoryContextError(msg)
    saved_reg5 = (
        lock.previous_metadata.saved_scratch_reg5 if lock.previous_metadata is not None else 0
    )
    report = recover_amd_device(
        session,
        discovery,
        bars=bars,
        timeout=max(timeout, _MIN_OPEN_RECOVERY_TIMEOUT_SECONDS),
        saved_scratch_reg5=saved_reg5,
    )
    return report.recovered


@dataclass(slots=True)
class _TelemetryState:
    """What telemetry remembers between reads."""

    usb_device: "UsbDeviceInfo | None" = None
    endpoint_bdf: "PciBdf | None" = None
    bridge_bdfs: "tuple[PciBdf, ...]" = ()
    fabric_layout: "PciFabricLayout | None" = None
    smu_metrics: AmdSmuMetricsReader | None = None


def _read_link_health_at_open(
    endpoint: "PciEndpoint",
) -> "tuple[PciLinkHealth | None, PciLinkHealth | None]":
    """Read the slot link and the card's own link once, while the device is being opened."""
    endpoint_link: PciLinkHealth | None = None
    with contextlib.suppress(PciCapabilityError):
        endpoint_link = endpoint.read_link_health()
    return endpoint.read_slot_link_health(), endpoint_link


@dataclass(frozen=True, slots=True)
class _CardAtOpen:
    endpoint: "PciEndpoint"
    # The slot link, then the card's own link, as read while the device was being opened.
    links: "tuple[PciLinkHealth | None, PciLinkHealth | None]"
    discovery: "AmdDiscovery"


def _find_card_at_open(session: "PciTransport") -> _CardAtOpen:
    """Route the bridges to the card and identify it, changing nothing on the GPU itself.

    Only PCI configuration space is written, which every open programs afresh and crash
    recovery does not repair; the card is only read. A failure here is no crash to recover.
    A card that is not AMD's is refused before anything is written to it
    (``UnsupportedCardError``), and the bridges routed to it are put back.
    """
    endpoint = open_pci_endpoint(session, check_endpoint=refuse_unsupported_card)
    links = _read_link_health_at_open(endpoint)
    return _CardAtOpen(endpoint, links, discover_amd(session, bars=endpoint.bars))


class MemoryContext:
    """Persistent gfx1200 GPU memory allocator, BAR0 transfer handle, and compute stream."""

    def __init__(  # noqa: PLR0913
        self,
        session: "PciTransport",
        discovery: "AmdDiscovery | None" = None,
        *,
        bars: "Iterable[PciBarInfo] | None" = None,
        timeout: float = 1.0,
        stream_options: StreamOptions | None = None,
        cold_boot: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self._owner_pid = os.getpid()
        self._counters = StreamCounters()
        self._stream_options = (
            StreamOptions.from_environment() if stream_options is None else stream_options
        ).effective()
        self._session: PciTransport = wrap_counting_session(session, self._counters)
        session = self._session
        self._closed = False
        self._poisoned = False
        self._allocations: dict[int, _Allocation] = {}
        self._reclaimed_at_exit: set[int] = set()
        self._sorted_vas: list[int] = []
        # Freed allocations stay mapped for reuse, keyed by mapped size: mapping and
        # unmapping cost a TLB flush each over USB.
        self._cached: dict[int, list[_Allocation]] = {}
        self._bars = setup_pci_bars(session) if bars is None else tuple(bars)
        self._discovery = discover_amd(session, bars=self._bars) if discovery is None else discovery
        self._timeout = timeout

        state = self._acquire_vmid0_state(cold_boot=cold_boot)
        self._memory = get_bar0_page_table_memory(session, self._bars)
        self._region: MmioRegion = self._memory.region
        self._bar_memory = BarMemory(self._region)
        self._root_physical_address = state.mm_base & _PHYSICAL_ADDRESS_MASK
        self._carve_out = plan_amd_scratch_carve_out(
            self._memory,
            self._root_physical_address,
            vram_size=self._discovery.vram_size,
            bar0_size=self._region.bar.size,
        )
        selected = self._carve_out.selected_free_range
        self._physical_allocator = TLSFAllocator(
            selected.size,
            base=selected.physical_address,
            block_size=PAGE_TABLE_SIZE,
        )
        self._virtual_allocator = TLSFAllocator(
            _ROOT_ENTRY_VA_SIZE,
            base=_VIRTUAL_ADDRESS_BASE,
            block_size=PAGE_TABLE_SIZE,
        )
        self._validate_root_and_allocator_isolation()
        self._manager = PageTableManager(
            self._memory,
            self._physical_allocator,
            flush=self._flush,
            root_physical_address=self._root_physical_address,
        )
        self._persistent_vector: AmdPersistentVectorController | None = None
        self._sdma: AmdSdmaController | None = None
        self._gc_hub_initialized = False
        self._mm_mappings_dirty = False
        self._bar_write_dirty = False
        self._hdp_read_dirty = False
        self._sdma_gl2_dirty = False
        self._clock_frequencies: tuple[AmdSmuClockFrequency, ...] = ()
        # Set before pinning, so close also undoes a pin that failed part-way.
        self._clocks_pinned = False
        self._device_lock: DeviceLock | None = None
        self._publisher: TelemetryPublisher | None = None
        self._recovered_on_open = False
        self._pci_link_health: PciLinkHealth | None = None
        self._pci_endpoint_link_health: PciLinkHealth | None = None
        self._telemetry = _TelemetryState()
        self._saved_scratch_reg5: int | None = None
        self._capture: StreamGraph | None = None
        self._graphs: set[StreamGraph] = set()
        self._graph_held: dict[StreamGraph, list[_Allocation]] = {}
        self._next_graph_id = 1
        self._unchecked_graph_errors: list[tuple[StreamGraph, int]] = []
        with _live_contexts_lock:
            _live_contexts.add(self)

    def _validate_root_and_allocator_isolation(self) -> None:
        selected = self._carve_out.selected_free_range
        root_end = self._root_physical_address + PAGE_TABLE_SIZE
        allocator_end = selected.physical_address + selected.size
        if self._root_physical_address < allocator_end and selected.physical_address < root_end:
            msg = "VMID0 root table overlaps the persistent physical allocator"
            raise MemoryContextError(msg)
        root_index = page_index(_VIRTUAL_ADDRESS_BASE, VmLevel.ROOT)
        if self._memory.read_entry(self._root_physical_address, root_index):
            msg = f"Persistent VA base 0x{_VIRTUAL_ADDRESS_BASE:X} does not have a fresh root entry"
            raise MemoryContextError(msg)

    def _acquire_vmid0_state(self, *, cold_boot: bool) -> Vmid0State:
        try:
            return read_vmid0_state(self._session, self._discovery, bars=self._bars)
        except AmdTlbStateError as vmid_error:
            if not cold_boot:
                raise
            try:
                amd_state = read_amd_state(self._session, self._discovery, bars=self._bars)
            except (AmdDiscoveryError, AmdStateError):
                raise vmid_error from None
            if amd_state.boot_state is not BootState.UNKNOWN or amd_state.psp_sos_status != 0:
                raise
            cold_boot_amd(self._session, self._discovery, bars=self._bars)
            return read_vmid0_state(self._session, self._discovery, bars=self._bars)

    def _stamp_scratch_reg5(self, lock: DeviceLock) -> None:
        cur = _read_scratch_reg5(self._session, self._discovery, self._bars)
        orig = 0 if cur == CHESTNUT_SCRATCH5_MAGIC else cur
        lock.update_saved_scratch_reg5(orig)
        _write_scratch_reg5(self._session, self._discovery, self._bars, CHESTNUT_SCRATCH5_MAGIC)
        self._saved_scratch_reg5 = orig

    @classmethod
    def open(  # noqa: PLR0913
        cls,
        device_info: "UsbDeviceInfo | None" = None,
        *,
        timeout: float = 1.0,
        stream_options: StreamOptions | None = None,
        high_performance: bool = True,
        auto_recover: bool = True,
        lock_dir: str | Path | None = None,
        transient: bool = False,
    ) -> Self:
        """Open a persistent GPU memory context on the selected or first discovered USB adapter.

        While the context is open, a background thread answers ``chestnut-smi`` and
        ``chestnut-doctor --telemetry`` run from other processes with this context's own
        telemetry. Pass ``transient=True`` for a context that takes one reading and closes:
        it starts no such thread, and a job that opens the device meanwhile waits for it.
        """
        selected = device_info
        if selected is None:
            devices = discover_usb_devices()
            if not devices:
                msg = "No accessible Chestnut USB adapter discovered"
                raise MemoryContextDeviceNotFoundError(msg)
            selected = devices[0]

        lock = DeviceLock.acquire(selected, lock_dir=lock_dir, transient=transient)
        try:
            session = open_usb_session(selected)
        except BaseException:
            with contextlib.suppress(OSError):
                lock.release(clean=not lock.was_dirty)
            raise

        gpu_state_changed = False
        try:
            card = _find_card_at_open(session)
            endpoint, discovery, bars = card.endpoint, card.discovery, card.endpoint.bars
            # From here on the GPU's own state may change, so a failure leaves a crash for
            # the next open to recover from.
            gpu_state_changed = True
            recovered = _recover_on_open_if_needed(
                session,
                discovery,
                bars=bars,
                lock=lock,
                location=selected.location,
                timeout=timeout,
                auto_recover=auto_recover,
            )
            context = cls(
                session,
                discovery,
                bars=bars,
                timeout=timeout,
                stream_options=stream_options,
            )
        except BaseException:
            with contextlib.suppress(Exception):
                session.close()
            with contextlib.suppress(OSError):
                lock.release(clean=not gpu_state_changed and not lock.was_dirty)
            raise

        context._device_lock = lock
        context._recovered_on_open = recovered
        context._pci_link_health, context._pci_endpoint_link_health = card.links
        context._telemetry = _TelemetryState(
            usb_device=selected,
            endpoint_bdf=endpoint.bdf,
            bridge_bdfs=endpoint.bridge_bdfs,
        )
        try:
            context._stamp_scratch_reg5(lock)
        except BaseException:
            context._poisoned = True
            with contextlib.suppress(Exception):
                context.close()
            raise

        if high_performance:
            context._clocks_pinned = True
            try:
                context._clock_frequencies = set_amd_high_performance(
                    context._session,
                    context._discovery,
                    bars=context._bars,
                )
            except BaseException:
                context._poisoned = True
                with contextlib.suppress(Exception):
                    context.close()
                raise
        # Last, so nothing above has to undo it.
        context._publisher = None if transient else context._start_publisher(lock)
        return context

    def _start_publisher(self, lock: DeviceLock) -> TelemetryPublisher | None:
        publisher = TelemetryPublisher(
            self._read_telemetry_for_viewer,
            lock_path=lock.lock_path,
            source=SnapshotSource.from_lock(lock.metadata),
        )
        try:
            publisher.start()
        except RuntimeError:
            # No thread to spare. The job runs; a viewer is told its owner did not answer.
            return None
        return publisher

    @property
    def clock_frequencies(self) -> "tuple[AmdSmuClockFrequency, ...]":
        return self._clock_frequencies

    @property
    def recovered_on_open(self) -> bool:
        return self._recovered_on_open

    @property
    def pci_link_health(self) -> "PciLinkHealth | None":
        """The link of the physical slot the card sits in, as read when the context opened.

        This is the wire that limits bandwidth to the card. None when the context was not
        opened through ``open`` or the slot port did not report a link.
        """
        return self._pci_link_health

    @property
    def pci_endpoint_link_health(self) -> "PciLinkHealth | None":
        """The card's own last-hop link, as read when the context opened.

        On a card with an on-die PCIe switch this link is internal to the card and stays at
        full speed whatever the slot negotiated; ``pci_link_health`` is the one to judge.
        """
        return self._pci_endpoint_link_health

    @_synchronized
    def __enter__(self) -> Self:
        self._ensure_usable()
        return self

    @_synchronized
    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: "TracebackType | None",
    ) -> None:
        self.close()

    def _ensure_usable(self) -> None:
        if self._owner_pid != os.getpid():
            raise MemoryContextForkedError
        if self._closed:
            raise MemoryContextClosedError
        if self._poisoned:
            raise MemoryContextPoisonedError

    @_synchronized
    def synchronize(self) -> None:
        self._sync(SyncReason.EXPLICIT)

    def _sync(self, reason: SyncReason) -> None:
        self._ensure_usable()
        self._refuse_in_capture(_SYNC_CALLS.get(reason, reason.value))
        started = time.perf_counter()
        try:
            controller = self._persistent_vector
            if controller is None:
                return
            with self._poison_on_error():
                try:
                    controller.synchronize(timeout=self._timeout)
                except AmdQueueTimeoutError as error:
                    raise StreamTimeoutError(self._fault_report(controller), str(error)) from error
        finally:
            self._counters.record_sync(reason, time.perf_counter() - started)
        self._check_graph_errors()

    @_synchronized
    def refuse_in_capture(self, call: str) -> None:
        self._refuse_in_capture(call)

    def _refuse_in_capture(self, call: str) -> None:
        graph = self._capture
        if graph is None:
            return
        label = current_label()
        detail = f"{call} is not allowed while capturing a graph"
        if label is not None:
            detail += f" (inside {label})"
        if graph.state is StreamGraphState.CAPTURING:
            graph.state = StreamGraphState.INVALID
            graph.invalid_reason = detail
        raise StreamCaptureError(detail)

    def _check_graph_errors(self) -> None:
        controller = self._persistent_vector
        if not self._unchecked_graph_errors or controller is None:
            return
        completed = controller.completed_value()
        pending: list[tuple[StreamGraph, int]] = []
        failed: list[int] = []
        for graph, value in self._unchecked_graph_errors:
            word = graph.error_word_virtual
            if word is None or graph.state is not StreamGraphState.READY:
                continue
            if value > completed:
                pending.append((graph, value))
                continue
            allocation, offset = self._access(word, 8)
            self._flush_hdp_for_bar_read()
            if any(self._region.read(allocation.physical_address + offset, 8)):
                failed.append(graph.graph_id)
        self._unchecked_graph_errors = pending
        if failed:
            names = ", ".join(str(graph_id) for graph_id in sorted(set(failed)))
            msg = f"an index inside graph {names} was out of range during replay"
            raise StreamGraphIndexError(msg)

    def _fault_report(self, controller: AmdPersistentVectorController) -> AmdStreamFaultReport:
        snapshot = controller.fault_snapshot()
        try:
            state = read_amd_state(self._session, self._discovery, bars=self._bars)
        except Exception:  # noqa: BLE001
            return AmdStreamFaultReport(snapshot, None, None)
        return AmdStreamFaultReport(snapshot, state.cp_status, state.gc_protection_fault_status)

    @_synchronized
    def stream_trace(self) -> StreamTrace | None:
        controller = self._persistent_vector
        return None if controller is None else controller.trace

    @property
    def stream_options(self) -> StreamOptions:
        return self._stream_options

    def _mark_mappings_changed(self, *, mm_dirty: bool = True) -> None:
        if mm_dirty:
            self._mm_mappings_dirty = True
        controller = self._persistent_vector
        if controller is not None:
            controller.mark_mappings_changed()

    def _ensure_open(self) -> None:
        """Like ``_ensure_usable``, but a quarantined context may still be inspected."""
        if self._owner_pid != os.getpid():
            raise MemoryContextForkedError
        if self._closed:
            raise MemoryContextClosedError

    def _telemetry_fabric_layout(self) -> "PciFabricLayout":
        layout = self._telemetry.fabric_layout
        if layout is None:
            layout = scan_pci_fabric(
                self._session,
                self._telemetry.endpoint_bdf,
                bridge_bdfs=self._telemetry.bridge_bdfs,
            )
            self._telemetry.fabric_layout = layout
        return layout

    def _read_dock_telemetry(self) -> "ChestnutDockTelemetry":
        reused_layout = self._telemetry.fabric_layout is not None
        try:
            return read_chestnut_dock_telemetry(
                self._session,
                usb_device=self._telemetry.usb_device,
                layout=self._telemetry_fabric_layout(),
            )
        except (PcieCompletionError, PcieLinkError, PcieRequestError):
            if not reused_layout:
                raise
        # A function on the remembered path stopped answering, which is what a card dropping
        # off the bus looks like. Walk the path again and report what is there now.
        self._telemetry.fabric_layout = None
        return read_chestnut_dock_telemetry(
            self._session,
            usb_device=self._telemetry.usb_device,
            layout=self._telemetry_fabric_layout(),
        )

    def _read_gpu_telemetry(
        self,
        dock: "ChestnutDockTelemetry",
    ) -> "tuple[GpuTelemetry | None, str | None]":
        slot_state = dock.fabric.slot_state
        if slot_state is not SlotState.ENDPOINT_PRESENT:
            return None, f"no card answers on the PCIe path (slot state: {slot_state.value})"
        reader = self._telemetry.smu_metrics
        if reader is None:
            reader = AmdSmuMetricsReader(
                self._session,
                self._discovery,
                self._bars,
                timeout=min(self._timeout, _TELEMETRY_SMU_TIMEOUT_SECONDS),
            )
            self._telemetry.smu_metrics = reader
        try:
            return amd_smu_to_gpu_telemetry(reader.read()), None
        except AmdSmuUnsupportedInterfaceError as error:
            return None, str(error)

    @_synchronized
    def read_telemetry(self) -> DeviceTelemetry:
        """Snapshot dock, link and GPU health without waiting on or flushing the stream.

        The dock half is read from PCI configuration space and the bridge's own registers.
        The GPU half asks the SMU for its metrics table, which the SMU writes into its own
        boot page, so no VRAM is taken and nothing needs undoing. Queued GPU work keeps
        running. Static facts (capability offsets, the SMU interface version)
        are read once and reused. ``gpu`` is None, with ``gpu_unavailable_reason`` set,
        when no card answers or its metrics cannot be read or decoded.

        A quarantined context can still be read. Raises ``StreamCaptureError`` during graph
        capture, because the reading cannot be replayed.
        """
        self._ensure_open()
        self._refuse_in_capture("read_telemetry")
        dock = self._read_dock_telemetry()
        gpu_read_failed = False
        try:
            gpu, gpu_unavailable_reason = self._read_gpu_telemetry(dock)
        except AmdSmuError as error:
            # The dock half still stands, and a sensor read must not take the workload down.
            gpu, gpu_unavailable_reason = None, f"SMU metrics read failed: {error}"
            gpu_read_failed = True
        return DeviceTelemetry(
            dock=dock,
            gpu=gpu,
            vram_total_bytes=self._discovery.vram_size,
            vram_allocated_bytes=sum(
                allocation.mapped_size for allocation in self._allocations.values()
            ),
            vram_cached_bytes=sum(
                allocation.mapped_size for bucket in self._cached.values() for allocation in bucket
            ),
            gpu_unavailable_reason=gpu_unavailable_reason,
            gpu_read_failed=gpu_read_failed,
        )

    @_synchronized
    def _read_telemetry_for_viewer(self) -> DeviceTelemetry:
        """Read telemetry for another process, called from the publisher's thread.

        ``read_telemetry`` during a capture marks the capture invalid, which is right when
        the job itself asks and wrong when someone is only watching it.
        """
        if self._capture is not None:
            detail = "the owner is capturing a graph, which a telemetry read would spoil"
            raise StreamCaptureError(detail)
        return self.read_telemetry()

    @_synchronized
    def clear_aer_errors(self) -> "ChestnutDockTelemetry":
        """Acknowledge the sticky link-error flags on the PCIe path and return what was cleared.

        The dock is read, exactly the active flags in that reading are cleared, and the
        reading is returned, so a flag is never erased without being reported. Clear before
        a workload and read telemetry after it to see which errors the workload caused.
        Only AER status registers are written, and none when nothing is logged. Raises
        ``StreamCaptureError`` during graph capture, because the write would happen once at
        capture and never on replay.
        """
        self._ensure_open()
        self._refuse_in_capture("clear_aer_errors")
        reported = self._read_dock_telemetry()
        clear_pci_aer_errors(self._session, reported.fabric)
        return reported

    @_synchronized
    def stream_counters(self) -> StreamCounters:
        return self._counters.snapshot()

    @_synchronized
    def reset_stream_counters(self) -> None:
        self._counters.reset()

    @_synchronized
    def query(self) -> bool:
        self._ensure_usable()
        self._refuse_in_capture("query")
        controller = self._persistent_vector
        if controller is None:
            return True
        with self._poison_on_error():
            return controller.query()

    @_synchronized
    def record_event(self) -> int:
        self._ensure_usable()
        self._refuse_in_capture("record_event")
        controller = self._persistent_vector
        if controller is None:
            return 0
        with self._poison_on_error():
            return controller.record_event()

    @staticmethod
    def _validate_empty_event_token(token: int) -> None:
        if isinstance(token, bool) or not isinstance(token, int) or token != 0:
            msg = f"event token must be 0 when no queue exists, got {token!r}"
            raise ValueError(msg)

    @_synchronized
    def event_query(self, token: int) -> bool:
        self._ensure_usable()
        self._refuse_in_capture("event_query")
        controller = self._persistent_vector
        if controller is None:
            self._validate_empty_event_token(token)
            return True
        controller._validate_event_token(token)  # noqa: SLF001
        with self._poison_on_error():
            return controller.event_query(token)

    @_synchronized
    def event_wait(self, token: int) -> None:
        self._ensure_usable()
        self._refuse_in_capture("event_wait")
        controller = self._persistent_vector
        if controller is None:
            self._validate_empty_event_token(token)
            return
        controller._validate_event_token(token)  # noqa: SLF001
        with self._poison_on_error():
            controller.event_wait(token, timeout=self._timeout)
        self._check_graph_errors()

    def _ensure_gc_hub_initialized(self, root_physical_address: int) -> None:
        if self._gc_hub_initialized:
            return
        # GC hub programming persists across submissions and serves both compute shaders
        # and gfx1200 SDMA0 (7.0.0), which translates VAs through GCVM.
        init_gc_hub(self._session, self._discovery, root_physical_address, bars=self._bars)
        self._gc_hub_initialized = True

    def _flush_mm(self, *, require_idle: bool = True) -> None:
        try:
            flush_mm_tlb(
                self._session,
                self._discovery,
                bars=self._bars,
                timeout=self._timeout,
                require_idle=require_idle,
            )
            if self._gc_hub_initialized:
                flush_gc_tlb(
                    self._session,
                    self._discovery,
                    bars=self._bars,
                    timeout=self._timeout,
                    require_idle=require_idle,
                )
        except Exception as error:
            self._poisoned = True
            msg = "AMD VMID0 TLB invalidation failed; GPU memory context is quarantined"
            raise MemoryContextFlushError(msg) from error
        self._mm_mappings_dirty = False

    def _flush_mm_for_sdma(self) -> None:
        self._flush_mm(require_idle=self._stream_options.host_flush_requires_idle)
        self._counters.tlb_flushes += 1

    def _flush(self) -> None:
        self._flush_mm(require_idle=True)

    def _flush_hdp_for_bar_read(self) -> None:
        if not self._hdp_read_dirty:
            return
        sdma = self._sdma
        if sdma is not None:
            with self._poison_on_error():
                sdma.flush_hdp()
        self._hdp_read_dirty = False
        self._bar_write_dirty = False

    def _write_bar_coherent(self, pa: int, payload: "ReadableBuffer", nbytes: int) -> None:
        if (pa & 3) != 0 or (nbytes & 3) != 0:
            self._flush_hdp_for_bar_read()
        self._bar_memory.write(pa, payload)
        self._bar_write_dirty = True

    @staticmethod
    def _validate_size(nbytes: int) -> None:
        if not isinstance(nbytes, int) or isinstance(nbytes, bool):
            msg = f"nbytes must be an integer, got {type(nbytes).__name__}"
            raise TypeError(msg)
        if nbytes < 0:
            msg = f"nbytes must be nonnegative, got {nbytes}"
            raise ValueError(msg)

    def _allocation(self, virtual_address: int) -> _Allocation:
        allocation = self._allocations.get(virtual_address)
        if allocation is None:
            raise AllocationNotFoundError(virtual_address)
        return allocation

    def _access(self, virtual_address: int, nbytes: int) -> tuple[_Allocation, int]:
        self._ensure_usable()
        self._validate_size(nbytes)
        allocation = self._allocations.get(virtual_address)
        if allocation is not None:
            offset = 0
        else:
            sorted_vas = getattr(self, "_sorted_vas", None)
            if sorted_vas is None:
                sorted_vas = sorted(self._allocations)
            idx = bisect.bisect_right(sorted_vas, virtual_address) - 1
            if idx < 0:
                raise AllocationNotFoundError(virtual_address)
            allocation = self._allocations[sorted_vas[idx]]
            offset = virtual_address - allocation.virtual_address
            if not (
                0 <= offset < allocation.requested_size
                or (nbytes == 0 and offset == allocation.requested_size)
            ):
                raise AllocationNotFoundError(virtual_address)
        if nbytes > allocation.requested_size - offset:
            raise MemoryAccessBoundsError(
                virtual_address,
                nbytes,
                allocation.requested_size - offset,
            )
        if self._capture is not None:
            self._capture.referenced.add(allocation.virtual_address)
        return allocation, offset

    @_synchronized
    def allocate(self, nbytes: int) -> int:
        self._ensure_usable()
        self._validate_size(nbytes)
        # A fresh mapping uses addresses no queued work touches, and cached memory is
        # reused in stream order, so asynchronous free needs no wait here.
        if not self._stream_options.async_free:
            self._sync(SyncReason.ALLOCATE)
        if nbytes == 0:
            msg = "nbytes must be positive for allocation"
            raise ValueError(msg)
        level = VmLevel.PDB0 if nbytes >= _LARGE_PAGE_SIZE else VmLevel.PTB
        alignment = _LARGE_PAGE_SIZE if level is VmLevel.PDB0 else PAGE_TABLE_SIZE
        mapped_size = (nbytes + alignment - 1) & -alignment
        virtual_address = self._allocate_mapped(nbytes, mapped_size, level, alignment)
        if self._capture is not None:
            self._capture.allocated.add(virtual_address)
        return virtual_address

    def _allocate_mapped(
        self, nbytes: int, mapped_size: int, level: VmLevel, alignment: int
    ) -> int:
        allocation = self._reuse(mapped_size)
        if allocation is not None:
            allocation = replace(allocation, requested_size=nbytes)
            self._allocations[allocation.virtual_address] = allocation
            bisect.insort(self._sorted_vas, allocation.virtual_address)
            self._counters.alloc_cache_hits += 1
            return allocation.virtual_address
        self._counters.alloc_cache_misses += 1
        try:
            return self._map_new(nbytes, mapped_size, level, alignment)
        except OutOfMemoryError:
            if not any(self._cached.values()) or self._capture is not None:
                raise
        self.empty_cache()
        return self._map_new(nbytes, mapped_size, level, alignment)

    def _reuse(self, mapped_size: int) -> _Allocation | None:
        if self._capture is not None:
            held = self._graph_held.get(self._capture, [])
            for index in range(len(held) - 1, -1, -1):
                if held[index].mapped_size == mapped_size:
                    return held.pop(index)
        cached = self._cached.get(mapped_size)
        return cached.pop() if cached is not None and cached else None

    def _map_new(self, nbytes: int, mapped_size: int, level: VmLevel, alignment: int) -> int:
        physical_address = self._physical_allocator.alloc(mapped_size, align=alignment)
        try:
            virtual_address = self._virtual_allocator.alloc(mapped_size, align=alignment)
        except Exception:
            self._physical_allocator.free(physical_address)
            raise

        try:
            self._manager.map_pages(
                virtual_address,
                physical_address,
                mapped_size // alignment,
                level,
                fragment=_LARGE_PAGE_FRAGMENT if level is VmLevel.PDB0 else 0,
            )
        except Exception:
            if getattr(self._manager, "quarantined", False):
                self._poisoned = True
            if not self._poisoned:
                self._virtual_allocator.free(virtual_address)
                self._physical_allocator.free(physical_address)
            raise

        self._mark_mappings_changed()
        self._allocations[virtual_address] = _Allocation(
            virtual_address=virtual_address,
            physical_address=physical_address,
            requested_size=nbytes,
            mapped_size=mapped_size,
            level=level,
        )
        bisect.insort(self._sorted_vas, virtual_address)
        return virtual_address

    @contextlib.contextmanager
    def _poison_on_error(self) -> "Generator[None]":
        try:
            yield
        except Exception:
            self._poisoned = True
            raise

    @contextlib.contextmanager
    def _dispatch_guard(self) -> "Generator[None]":
        try:
            yield
        except _PRE_EXECUTION_ERRORS:
            controller = self._persistent_vector
            if controller is not None and controller.quarantined:
                self._poisoned = True
            raise
        except Exception:
            self._poisoned = True
            raise

    def _dispatch(  # noqa: PLR0913
        self,
        operation: AmdElementwiseOperation,
        input_a_va: int,
        input_b_va: int | None,
        output_va: int,
        element_count: int,
        *,
        alpha: float = 1.0,
        dtype: AmdElementwiseDType = AmdElementwiseDType.FP32,
        matmul_spec: AmdMatmulSpec | None = None,
        conv_spec: AmdConvSpec | None = None,
        random_spec: AmdRandomSpec | None = None,
        wait: bool = False,
    ) -> None:
        self._ensure_usable()
        operands = _elementwise_operands(
            operation,
            input_a_va,
            input_b_va,
            output_va,
            element_count,
            matmul_spec,
            conv_spec,
            dtype,
            random_spec,
        )
        element_size = dtype.element_size
        self._access(input_a_va, operands.input_a_count * element_size)
        if input_b_va is not None:
            self._access(input_b_va, operands.input_b_count * element_size)
        self._access(output_va, operands.output_count * element_size)
        with self._dispatch_guard():
            run_amd_elementwise(
                self._session,
                self._discovery,
                operation,
                input_a_va,
                input_b_va,
                output_va,
                element_count,
                bars=self._bars,
                allocator=self._physical_allocator,
                carve_out=self._carve_out,
                alpha=alpha,
                matmul_spec=matmul_spec,
                conv_spec=conv_spec,
                dtype=dtype,
                random_spec=random_spec,
                persistent_controller=self._vector_controller(),
                wait=wait,
                timeout=self._timeout,
            )

    def _vector_controller(self) -> AmdPersistentVectorController:
        self._ensure_usable()
        controller = self._persistent_vector
        if controller is not None:
            return controller
        gc, nbif = _validated_instances(self._discovery)
        state = read_amd_state(self._session, self._discovery, bars=self._bars)
        if state.boot_state is not BootState.AM_PARTIAL_BOOT_CANDIDATE:
            msg = f"AMD queue creation requires a valid partial boot, got {state.boot_state.value}"
            raise AmdQueueStateError(msg)
        health = read_amd_gfx(self._session, self._discovery, bars=self._bars)
        if health.reset_readiness is not AmdGfxReadiness.READY:
            blockers = ", ".join(blocker.value for blocker in health.reset_blockers)
            msg = f"AMD queue creation is not ready: {blockers}"
            raise AmdQueueStateError(msg)
        vmid0 = read_vmid0_state(self._session, self._discovery, bars=self._bars)
        root_physical_address = vmid0.mm_base & _PHYSICAL_ADDRESS_MASK
        if root_physical_address != self._root_physical_address:
            msg = "VMID0 root changed after the persistent memory context was opened"
            raise AmdQueueStateError(msg)

        self._ensure_gc_hub_initialized(root_physical_address)

        def gc_flush() -> None:
            flush_gc_tlb(
                self._session,
                self._discovery,
                bars=self._bars,
                timeout=self._timeout,
                require_idle=self._stream_options.host_flush_requires_idle,
            )

        controller = AmdPersistentVectorController(
            get_bar0_page_table_memory(self._session, self._bars),
            self._carve_out,
            root_physical_address=root_physical_address,
            gc=gc,
            nbif=nbif,
            vram=self._region,
            doorbell=get_mmio_region(self._session, self._bars, 2),
            mmio=get_mmio_region(self._session, self._bars, 5),
            mc_base=read_mc_base(self._session, self._discovery, bars=self._bars),
            gc_flush=gc_flush,
            mm_flush=self._flush,
            allocator=self._physical_allocator,
            counters=self._counters,
            options=self._stream_options,
        )
        if self._sdma_gl2_dirty:
            controller.mark_sdma_write()
            self._sdma_gl2_dirty = False
        self._persistent_vector = controller
        return controller

    def _should_use_sdma(self, nbytes: int) -> bool:
        return (
            nbytes >= AMD_SDMA_MIN_TRANSFER_BYTES
            and self._stream_options.sdma_transfers
            and isinstance(self._session, Asm24BulkDma)
        )

    @contextlib.contextmanager
    def _sdma_guard(self) -> "Generator[None]":
        try:
            yield
        except OutOfMemoryError:
            sdma = self._sdma
            if sdma is not None and sdma.quarantined:
                self._poisoned = True
            raise
        except Exception:
            self._poisoned = True
            raise

    def _sdma_controller(self) -> AmdSdmaController:
        self._ensure_usable()
        sdma = self._sdma
        if sdma is not None:
            return sdma
        if not isinstance(self._session, Asm24BulkDma):
            msg = "AMD SDMA0 requires an Asm24BulkDma transport"
            raise AmdSdmaStateError(msg)
        gc, nbif, sdma0 = validate_sdma_instances(self._discovery)
        state = read_amd_state(self._session, self._discovery, bars=self._bars)
        if state.boot_state is not BootState.AM_PARTIAL_BOOT_CANDIDATE:
            msg = f"AMD SDMA0 requires a valid partial boot, got {state.boot_state.value}"
            raise AmdSdmaStateError(msg)
        vmid0 = read_vmid0_state(self._session, self._discovery, bars=self._bars)
        root_physical_address = vmid0.mm_base & _PHYSICAL_ADDRESS_MASK
        if root_physical_address != self._root_physical_address:
            msg = "VMID0 root changed after the persistent memory context was opened"
            raise AmdSdmaStateError(msg)

        self._ensure_gc_hub_initialized(root_physical_address)

        sdma = AmdSdmaController(
            self._session,
            self._memory,
            self._physical_allocator,
            root_physical_address=root_physical_address,
            gc=gc,
            nbif=nbif,
            sdma0=sdma0,
            vram=self._region,
            doorbell=get_mmio_region(self._session, self._bars, 2),
            mmio=get_mmio_region(self._session, self._bars, 5),
            mm_flush=self._flush_mm_for_sdma,
        )
        self._sdma = sdma
        return sdma

    def _prepare_sdma_transfer(self) -> AmdSdmaController:
        sdma = self._sdma_controller()
        if not sdma.started:
            try:
                sdma.ensure_started()
            except OutOfMemoryError:
                if sdma.quarantined or not any(self._cached.values()) or self._capture is not None:
                    raise
                self.empty_cache()
                sdma.ensure_started()
        if self._mm_mappings_dirty:
            self._flush_mm_for_sdma()
        return sdma

    @_synchronized
    def run_amd_elementwise(  # noqa: PLR0913, PLR0917
        self,
        operation: AmdElementwiseOperation,
        input_a_va: int,
        input_b_va: int | None,
        output_va: int,
        element_count: int,
        alpha: float = 1.0,
        dtype: AmdElementwiseDType = AmdElementwiseDType.FP32,
    ) -> None:
        self._dispatch(
            operation, input_a_va, input_b_va, output_va, element_count, alpha=alpha, dtype=dtype
        )

    @_synchronized
    def run_amd_random(
        self,
        operation: AmdElementwiseOperation,
        output_va: int,
        element_count: int,
        spec: AmdRandomSpec,
    ) -> None:
        self._refuse_in_capture("random number generation")
        if operation not in (
            AmdElementwiseOperation.RANDOM_UNIFORM,
            AmdElementwiseOperation.RANDOM_NORMAL,
        ):
            msg = f"Random generation does not support {operation!r}"
            raise ValueError(msg)
        stream_options = getattr(self, "_stream_options", None)
        wait = True if stream_options is None else not stream_options.async_rng
        self._dispatch(
            operation,
            output_va,
            None,
            output_va,
            element_count,
            random_spec=spec,
            wait=wait,
        )

    @_synchronized
    def run_amd_matmul(
        self,
        input_a_va: int,
        input_b_va: int,
        output_va: int,
        spec: AmdMatmulSpec,
    ) -> None:
        self._dispatch(
            AmdElementwiseOperation.MATMUL,
            input_a_va,
            input_b_va,
            output_va,
            _validated(spec).output_element_count,
            matmul_spec=spec,
        )

    @_synchronized
    def run_amd_row_add(
        self,
        input_a_va: int,
        input_b_va: int,
        output_va: int,
        spec: AmdMatmulSpec,
        alpha: float = 1.0,
    ) -> None:
        self._dispatch(
            AmdElementwiseOperation.ROW_ADD,
            input_a_va,
            input_b_va,
            output_va,
            _validated(spec).output_element_count,
            alpha=alpha,
            matmul_spec=spec,
        )

    @_synchronized
    def run_amd_column_sum(
        self,
        input_a_va: int,
        output_va: int,
        spec: AmdMatmulSpec,
    ) -> None:
        self._dispatch(
            AmdElementwiseOperation.COLUMN_SUM,
            input_a_va,
            None,
            output_va,
            _validated(spec).n,
            matmul_spec=spec,
        )

    @_synchronized
    def run_amd_conv2d(
        self,
        input_va: int,
        weight_va: int,
        output_va: int,
        spec: AmdConvSpec,
    ) -> None:
        self._dispatch(
            AmdElementwiseOperation.CONV2D,
            input_va,
            weight_va,
            output_va,
            _validated(spec).output_element_count,
            conv_spec=spec,
        )

    @_synchronized
    def run_amd_max_pool(self, input_va: int, output_va: int, spec: AmdConvSpec) -> None:
        self._dispatch(
            AmdElementwiseOperation.MAX_POOL,
            input_va,
            None,
            output_va,
            _validated(spec).output_element_count,
            conv_spec=spec,
        )

    @_synchronized
    def run_amd_avg_pool(self, input_va: int, output_va: int, spec: AmdConvSpec) -> None:
        self._dispatch(
            AmdElementwiseOperation.AVG_POOL,
            input_va,
            None,
            output_va,
            _validated(spec).output_element_count,
            conv_spec=spec,
        )

    @_synchronized
    def run_amd_max_pool_with_indices(
        self,
        input_va: int,
        output_va: int,
        indices_va: int,
        spec: AmdConvSpec,
    ) -> None:
        self._dispatch(
            AmdElementwiseOperation.MAX_POOL_WITH_INDICES,
            input_va,
            indices_va,
            output_va,
            _validated(spec).output_element_count,
            conv_spec=spec,
        )

    @_synchronized
    def run_amd_batch_norm(
        self,
        input_va: int,
        packed_va: int,
        output_va: int,
        spec: AmdConvSpec,
        epsilon: float,
    ) -> None:
        if not math.isfinite(epsilon) or epsilon <= 0:
            msg = f"batch-norm epsilon must be finite and positive, got {epsilon!r}"
            raise ValueError(msg)
        self._dispatch(
            AmdElementwiseOperation.BATCH_NORM,
            input_va,
            packed_va,
            output_va,
            _validated(spec).output_element_count,
            alpha=epsilon,
            conv_spec=spec,
        )

    @_synchronized
    def run_amd_spec_operation(  # noqa: PLR0913, PLR0917
        self,
        operation: AmdElementwiseOperation,
        input_a_va: int,
        input_b_va: int | None,
        output_va: int,
        spec: AmdMatmulSpec | AmdConvSpec,
        alpha: float = 1.0,
    ) -> None:
        element_count = _implied_element_count(operation, spec)
        self._dispatch(
            operation,
            input_a_va,
            input_b_va,
            output_va,
            element_count,
            alpha=alpha,
            matmul_spec=spec if isinstance(spec, AmdMatmulSpec) else None,
            conv_spec=spec if isinstance(spec, AmdConvSpec) else None,
        )

    @_synchronized
    def run_amd_generic(  # noqa: PLR0913, PLR0917
        self,
        operation: int,
        sizes: tuple[int, ...],
        output: tuple[int, AmdElementwiseDType, tuple[int, ...]],
        inputs: tuple[tuple[int, AmdElementwiseDType, tuple[int, ...]] | None, ...],
        scalars: tuple[int | float, int | float] = (1, 0),
        extras: tuple[int, int, int, int] = (0, 0, 0, -1),
    ) -> None:
        self._ensure_usable()
        op = AmdGenericOperation(operation)
        if op in (AmdGenericOperation.DROPOUT, AmdGenericOperation.DROPOUT_MASK):
            self._refuse_in_capture("random number generation")
        spec = AmdGenericSpec(
            op,
            tuple(sizes),
            AmdGenericOperand(output[0], output[1], tuple(output[2])),
            tuple(
                None
                if operand is None
                else AmdGenericOperand(operand[0], operand[1], tuple(operand[2]))
                for operand in inputs
            ),
            scalars,
            (int(extras[0]), int(extras[1]), int(extras[2]), int(extras[3])),
        )
        spans = validate_generic_spec(spec)
        spec = coalesce_generic_spec(spec)
        for va, nbytes in spans:
            self._access(va, nbytes)
        kernel = generic_kernel(generic_signature(spec))
        if self._stream_options.verify:

            def launch(output_va: int, *, wait: bool) -> None:
                relocated = replace(spec, output=replace(spec.output, va=output_va))
                self._vector_controller().execute_generic(
                    kernel, relocated, timeout=self._timeout, wait=wait, validated=True
                )

            self._run_verified(spec.operation.name, spec.output.dtype, spans[0], spans[1:], launch)
            return
        with self._dispatch_guard():
            self._vector_controller().execute_generic(
                kernel, spec, timeout=self._timeout, wait=False, validated=True
            )

    @_synchronized
    def run_amd_wmma_matmul(  # noqa: PLR0913
        self,
        dtype: AmdElementwiseDType,
        sizes: tuple[int, int, int, int],
        a: tuple[int, tuple[int, int, int]],
        b: tuple[int, tuple[int, int, int]],
        c: tuple[int, tuple[int, int, int]],
        *,
        out_dtype: AmdElementwiseDType | None = None,
    ) -> None:
        self._ensure_usable()
        batch, m, n, k = sizes
        operands = (AmdMatmulOperand(va, tuple(strides)) for va, strides in (a, b, c))
        spec = AmdWmmaMatmulSpec(dtype, batch, m, n, k, *operands, out_dtype)
        spans = validate_wmma_matmul_spec(spec)
        for va, nbytes in spans:
            self._access(va, nbytes)
        kernel = wmma_matmul_kernel(dtype, out_dtype=out_dtype)
        if self._stream_options.verify:

            def launch(output_va: int, *, wait: bool) -> None:
                relocated = replace(spec, c=replace(spec.c, va=output_va))
                self._vector_controller().execute_wmma_matmul(
                    kernel, relocated, timeout=self._timeout, wait=wait, validated=True
                )

            output_dtype = wmma_output_dtype(spec)
            self._run_verified("WMMA_MATMUL", output_dtype, spans[2], spans[:2], launch)
            return
        with self._dispatch_guard():
            self._vector_controller().execute_wmma_matmul(
                kernel, spec, timeout=self._timeout, wait=False, validated=True
            )

    @_synchronized
    def run_amd_gemv(  # noqa: PLR0913 - dtype, sizes and three buffers
        self,
        dtype: AmdElementwiseDType,
        sizes: tuple[int, int],
        w_va: int,
        x_va: int,
        y_va: int,
        *,
        out_dtype: AmdElementwiseDType | None = None,
    ) -> None:
        """``y[n] = sum_k w[n, k] * x[k]`` with contiguous ``w`` ``[n][k]``, ``x`` and ``y``."""
        self._ensure_usable()
        n, k = sizes
        spec = AmdGemvSpec(dtype, n, k, w_va, x_va, y_va, out_dtype)
        spans = validate_gemv_spec(spec)
        for va, nbytes in spans:
            self._access(va, nbytes)
        kernel = gemv_kernel(dtype, out_dtype=out_dtype)
        if self._stream_options.verify:

            def launch(output_va: int, *, wait: bool) -> None:
                self._vector_controller().execute_gemv(
                    kernel,
                    replace(spec, y_va=output_va),
                    timeout=self._timeout,
                    wait=wait,
                    validated=True,
                )

            self._run_verified("GEMV", gemv_output_dtype(spec), spans[2], spans[:2], launch)
            return
        with self._dispatch_guard():
            self._vector_controller().execute_gemv(
                kernel, spec, timeout=self._timeout, wait=False, validated=True
            )

    @_synchronized
    def run_amd_rows_matmul(  # noqa: PLR0913 - dtype, sizes and three buffers
        self,
        dtype: AmdElementwiseDType,
        sizes: tuple[int, int, int],
        x_va: int,
        w_va: int,
        y_va: int,
        *,
        out_dtype: AmdElementwiseDType | None = None,
    ) -> None:
        """``y[m, n] = sum_k x[m, k] * w[n, k]``, contiguous row-major, for 2 to 32 rows."""
        self._ensure_usable()
        m, n, k = sizes
        spec = AmdRowsMatmulSpec(dtype, m, n, k, x_va, w_va, y_va, out_dtype)
        spans = validate_rows_matmul_spec(spec)
        for va, nbytes in spans:
            self._access(va, nbytes)
        kernel = rows_matmul_kernel(dtype, out_dtype=out_dtype)
        if self._stream_options.verify:

            def launch(output_va: int, *, wait: bool) -> None:
                self._vector_controller().execute_rows_matmul(
                    kernel,
                    replace(spec, y_va=output_va),
                    timeout=self._timeout,
                    wait=wait,
                    validated=True,
                )

            output_dtype = rows_matmul_output_dtype(spec)
            self._run_verified("ROWS_MATMUL", output_dtype, spans[2], spans[:2], launch)
            return
        with self._dispatch_guard():
            self._vector_controller().execute_rows_matmul(
                kernel, spec, timeout=self._timeout, wait=False, validated=True
            )

    @_synchronized
    def run_amd_fp32_matmul(  # noqa: PLR0913
        self,
        sizes: tuple[int, int, int, int],
        a: tuple[int, tuple[int, int, int]],
        b: tuple[int, tuple[int, int, int]],
        c: tuple[int, tuple[int, int, int]],
        *,
        bias_va: int = 0,
        bias_stride: int = 1,
    ) -> None:
        self._ensure_usable()
        batch, m, n, k = sizes
        operands = (AmdMatmulOperand(va, tuple(strides)) for va, strides in (a, b, c))
        spec = AmdFp32MatmulSpec(
            batch, m, n, k, *operands, bias_va=int(bias_va), bias_stride=int(bias_stride)
        )
        spans = validate_fp32_matmul_spec(spec)
        for va, nbytes in spans:
            self._access(va, nbytes)
        kernel = fp32_matmul_kernel()
        if self._stream_options.verify:

            def launch(output_va: int, *, wait: bool) -> None:
                relocated = replace(spec, c=replace(spec.c, va=output_va))
                self._vector_controller().execute_fp32_matmul(
                    kernel, relocated, timeout=self._timeout, wait=wait, validated=True
                )

            self._run_verified("FP32_MATMUL", AmdElementwiseDType.FP32, spans[0], spans[1:], launch)
            return
        with self._dispatch_guard():
            self._vector_controller().execute_fp32_matmul(
                kernel, spec, timeout=self._timeout, wait=False, validated=True
            )

    @_synchronized
    def run_amd_reduce(  # noqa: PLR0913, PLR0917
        self,
        operation: int,
        sizes: tuple[int, ...],
        output: tuple[int, AmdElementwiseDType, tuple[int, ...]],
        source: tuple[int, AmdElementwiseDType, tuple[int, ...]],
        extent: int,
        stride: int,
        *,
        splits: int = 1,
        out_aux_va: int = 0,
        in1_va: int = 0,
    ) -> None:
        self._ensure_usable()
        spec = AmdReduceSpec(
            AmdReduceOperation(operation),
            tuple(sizes),
            AmdGenericOperand(output[0], output[1], tuple(output[2])),
            AmdGenericOperand(source[0], source[1], tuple(source[2])),
            int(extent),
            int(stride),
            int(splits),
            int(out_aux_va),
            int(in1_va),
        )
        spans = validate_reduce_spec(spec)
        spec = coalesce_reduce_spec(spec)
        for va, nbytes in spans:
            self._access(va, nbytes)
        kernel = reduce_kernel(reduce_signature(spec))
        if self._stream_options.verify:

            def launch(output_va: int, *, wait: bool) -> None:
                relocated = replace(spec, output=replace(spec.output, va=output_va))
                self._vector_controller().execute_reduce(
                    kernel, relocated, timeout=self._timeout, wait=wait, validated=True
                )

            out_count = 2 if spec.out_aux_va != 0 else 1
            self._run_verified(
                spec.operation.name, spec.output.dtype, spans[0], spans[out_count:], launch
            )
            return
        with self._dispatch_guard():
            self._vector_controller().execute_reduce(
                kernel, spec, timeout=self._timeout, wait=False, validated=True
            )

    @_synchronized
    def run_amd_scan(self, spec: AmdScanSpec) -> None:
        self._ensure_usable()
        spans = validate_scan_spec(spec)
        if spec.operation in (AmdScanOperation.CUMSUM, AmdScanOperation.CUMPROD):
            spec = coalesce_scan_spec(spec)
        for va, nbytes in spans:
            self._access(va, nbytes)
        kernel = scan_kernel(scan_signature(spec))
        if self._stream_options.verify:
            if spec.tile_totals_va != 0 or spec.comp_va != 0:
                self._counters.verify_skipped += 1
                with self._dispatch_guard():
                    self._vector_controller().execute_scan(
                        kernel, spec, timeout=self._timeout, wait=False, validated=True
                    )
                return

            def launch(output_va: int, *, wait: bool) -> None:
                relocated = replace(spec, output=replace(spec.output, va=output_va))
                self._vector_controller().execute_scan(
                    kernel, relocated, timeout=self._timeout, wait=wait, validated=True
                )

            self._run_verified(spec.operation.name, spec.output.dtype, spans[0], spans[1:], launch)
            return
        with self._dispatch_guard():
            self._vector_controller().execute_scan(
                kernel, spec, timeout=self._timeout, wait=False, validated=True
            )

    @_synchronized
    def run_amd_compact(self, spec: AmdCompactSpec) -> None:
        self._ensure_usable()
        spans = validate_compact_spec(spec)
        for va, nbytes in spans:
            self._access(va, nbytes)
        kernel = compact_kernel(compact_signature(spec))
        if self._stream_options.verify:

            def launch(output_va: int, *, wait: bool) -> None:
                relocated = replace(spec, out_va=output_va)
                self._vector_controller().execute_compact(
                    kernel, relocated, timeout=self._timeout, wait=wait, validated=True
                )

            self._run_verified(spec.operation.name, spec.out_dtype, spans[0], spans[1:], launch)
            return
        with self._dispatch_guard():
            self._vector_controller().execute_compact(
                kernel, spec, timeout=self._timeout, wait=False, validated=True
            )

    @_synchronized
    def run_amd_sort(self, spec: AmdSortSpec) -> None:
        self._ensure_usable()
        spans = validate_sort_spec(spec)
        if spec.operation is AmdSortOperation.SORT_LDS:
            spec = coalesce_sort_spec(spec)
        for va, nbytes in spans:
            self._access(va, nbytes)
        kernel = sort_kernel(spec.source.dtype)
        if self._stream_options.verify:
            single_val = (
                spec.operation in (AmdSortOperation.SORT_LDS, AmdSortOperation.SORT_SCATTER_OUT)
                and spec.out_values is not None
                and spec.out_indices is None
            )
            single_idx = (
                spec.operation in (AmdSortOperation.SORT_LDS, AmdSortOperation.SORT_SCATTER_OUT)
                and spec.out_indices is not None
                and spec.out_values is None
            )
            if not (single_val or single_idx):
                self._counters.verify_skipped += 1
                with self._dispatch_guard():
                    self._vector_controller().execute_sort(
                        kernel, spec, timeout=self._timeout, wait=False, validated=True
                    )
                return

            def launch(output_va: int, *, wait: bool) -> None:
                if single_val and spec.out_values is not None:
                    relocated = replace(spec, out_values=replace(spec.out_values, va=output_va))
                elif spec.out_indices is not None:
                    relocated = replace(spec, out_indices=replace(spec.out_indices, va=output_va))
                else:
                    relocated = spec
                self._vector_controller().execute_sort(
                    kernel, relocated, timeout=self._timeout, wait=wait, validated=True
                )

            out_dt = spec.source.dtype if single_val else AmdElementwiseDType.INT64
            self._run_verified(spec.operation.name, out_dt, spans[0], spans[1:], launch)
            return
        with self._dispatch_guard():
            self._vector_controller().execute_sort(
                kernel, spec, timeout=self._timeout, wait=False, validated=True
            )

    @_synchronized
    def run_amd_scatter(self, spec: AmdScatterSpec) -> None:
        self._ensure_usable()
        spans = validate_scatter_spec(spec)
        for va, nbytes in spans:
            self._access(va, nbytes)
        if spec.index_elements == 0 or spec.dim_size == 0:
            return
        kernel = scatter_kernel(scatter_signature(spec))
        if self._stream_options.verify:
            if spec.error_va != 0:
                self._counters.verify_skipped += 1
                with self._dispatch_guard():
                    self._vector_controller().execute_scatter(
                        kernel, spec, timeout=self._timeout, wait=False, validated=True
                    )
                return

            def launch(output_va: int, *, wait: bool) -> None:
                relocated = replace(spec, output=replace(spec.output, va=output_va))
                self._vector_controller().execute_scatter(
                    kernel, relocated, timeout=self._timeout, wait=wait, validated=True
                )

            self._run_verified(spec.operation.name, spec.output.dtype, spans[0], spans[-2:], launch)
            return
        with self._dispatch_guard():
            self._vector_controller().execute_scatter(
                kernel, spec, timeout=self._timeout, wait=False, validated=True
            )

    @_synchronized
    def run_amd_im2col(self, spec: AmdIm2ColAnySpec) -> None:
        self._ensure_usable()
        spans = validate_im2col_spec(spec)
        for va, nbytes in spans:
            self._access(va, nbytes)
        kernel = im2col_kernel(im2col_signature(spec))
        if self._stream_options.verify:

            def launch(output_va: int, *, wait: bool) -> None:
                relocated = replace(spec, out_va=output_va)
                self._vector_controller().execute_im2col(
                    kernel, relocated, timeout=self._timeout, wait=wait, validated=True
                )

            self._run_verified(spec.operation.name, spec.dtype, spans[0], spans[1:], launch)
            return
        with self._dispatch_guard():
            self._vector_controller().execute_im2col(
                kernel, spec, timeout=self._timeout, wait=False, validated=True
            )

    @_synchronized
    def run_amd_custom_kernel(self, spec: AmdCustomLaunchSpec) -> None:
        self._ensure_usable()
        max_image_bytes = None if self._capture is not None else AMD_CUSTOM_MAX_IMAGE_BYTES
        spans = validate_custom_launch_spec(spec, max_image_bytes=max_image_bytes)
        for va, nbytes in spans:
            self._access(va, nbytes)
        if self._stream_options.verify:
            self._counters.verify_skipped += 1
        with self._dispatch_guard():
            self._vector_controller().execute_custom(
                spec, timeout=self._timeout, wait=False, validated=True
            )

    def _run_verified(
        self,
        label: str,
        dtype: AmdElementwiseDType,
        output_span: tuple[int, int],
        input_spans: tuple[tuple[int, int], ...],
        launch: "Callable[..., None]",
    ) -> None:
        output_va, output_bytes = output_span
        if any(
            va < output_va + output_bytes and output_va < va + nbytes for va, nbytes in input_spans
        ):
            self._counters.verify_skipped += 1
            with self._dispatch_guard():
                launch(output_va, wait=False)
            return
        scratch = self.allocate(output_bytes)
        try:
            # Copy in the output's own dtype: a BOOL copy normalizes every byte to 0 or 1.
            snapshot = AmdGenericSpec(
                AmdGenericOperation.COPY,
                (output_bytes // dtype.element_size,),
                AmdGenericOperand(scratch, dtype, (1,)),
                (AmdGenericOperand(output_va, dtype, (1,)),),
                (1.0, 0.0),
                (0, 0, 0, -1),
            )
            validate_generic_spec(snapshot)
            copy_kernel = generic_kernel(generic_signature(snapshot))
            with self._dispatch_guard():
                controller = self._vector_controller()
                controller.execute_generic(copy_kernel, snapshot, timeout=self._timeout, wait=False)
                launch(output_va, wait=False)
            actual = self.read_va(output_va, output_bytes)
            controller.mark_mappings_changed()  # the reference runs after a host flush
            with self._dispatch_guard():
                launch(scratch, wait=True)
            expected = self.read_va(scratch, output_bytes)
        finally:
            self.free(scratch)
        self._counters.verify_checked += 1
        if actual != expected:
            first = next(i for i, (a, b) in enumerate(zip(actual, expected, strict=True)) if a != b)
            raise StreamVerifyError(label, first // dtype.element_size)

    @_synchronized
    def free(self, va: int) -> None:
        if va in self._reclaimed_at_exit and (self._closed or va not in self._allocations):
            self._reclaimed_at_exit.discard(va)
            return
        self._ensure_usable()
        if not self._stream_options.async_free:
            self._sync(SyncReason.FREE)
        allocation = self._allocation(va)
        del self._allocations[va]
        del self._sorted_vas[bisect.bisect_left(self._sorted_vas, va)]
        if self._capture is not None:
            self._capture.frees_during_capture += 1
        # A ready graph that addresses the block keeps it; otherwise a capture in progress
        # holds it, so only that capture can reuse it.
        holder = next((graph for graph in self._graphs if graph.touches(va)), self._capture)
        if holder is not None:
            self._graph_held.setdefault(holder, []).append(allocation)
            return
        self._cached.setdefault(allocation.mapped_size, []).append(allocation)

    @_synchronized
    def empty_cache(self) -> None:
        self._ensure_usable()
        self._refuse_in_capture("empty_cache")
        if not any(self._cached.values()):
            return
        self._sync(SyncReason.MAPPING_CHANGE)
        # A free triggered by garbage collection during the wait or the unmap below lands
        # in the cache too; only the entries snapshotted here are released.
        cached = [allocation for bucket in self._cached.values() for allocation in bucket]
        leaves = []
        for allocation in cached:
            leaf_size = _LARGE_PAGE_SIZE if allocation.level is VmLevel.PDB0 else PAGE_TABLE_SIZE
            leaves.extend(
                range(
                    allocation.virtual_address + allocation.mapped_size - leaf_size,
                    allocation.virtual_address - 1,
                    -leaf_size,
                )
            )
        try:
            self._manager.unmap_many(leaves)
            self._mark_mappings_changed(mm_dirty=False)
        except MemoryContextFlushError:
            raise
        except Exception as error:
            self._poisoned = True
            msg = "GPU allocation cleanup failed; memory context is quarantined"
            raise MemoryContextCleanupError(msg) from error
        released = {id(allocation) for allocation in cached}
        for size, bucket in list(self._cached.items()):
            kept = [allocation for allocation in bucket if id(allocation) not in released]
            if kept:
                self._cached[size] = kept
            else:
                del self._cached[size]
        for allocation in cached:
            self._virtual_allocator.free(allocation.virtual_address)
            self._physical_allocator.free(allocation.physical_address)

    @_synchronized
    def write_va(self, va: int, data: "ReadableBuffer") -> None:
        with _open_byte_view(data, writable=False) as view:
            nbytes = view.nbytes
            self._sync(SyncReason.HOST_WRITE)
            allocation, allocation_offset = self._access(va, nbytes)
            if nbytes == 0:
                return
            payload: ReadableBuffer = data if isinstance(data, bytes) else view
            if self._should_use_sdma(nbytes):
                with self._sdma_guard():
                    sdma = self._prepare_sdma_transfer()
                    sdma.copy_h2d(
                        va,
                        payload,
                        timeout=max(self._timeout, _SDMA_H2D_MIN_TIMEOUT_SECONDS),
                        flush_bar_writes=self._bar_write_dirty,
                    )
                self._bar_write_dirty = False
                self._hdp_read_dirty = True
                controller = self._persistent_vector
                if controller is not None:
                    controller.mark_sdma_write()
                else:
                    self._sdma_gl2_dirty = True
                return
            self._write_bar_coherent(
                allocation.physical_address + allocation_offset,
                payload,
                nbytes,
            )

    @_synchronized
    def read_va_into(self, va: int, buffer: "WritableBuffer") -> int:
        with _open_byte_view(buffer, writable=True) as view:
            nbytes = view.nbytes
            self._sync(SyncReason.HOST_READ)
            allocation, allocation_offset = self._access(va, nbytes)
            if nbytes == 0:
                return 0
            if self._should_use_sdma(nbytes):
                with self._sdma_guard():
                    sdma = self._prepare_sdma_transfer()
                    count = sdma.copy_d2h_into(
                        va,
                        view,
                        timeout=max(self._timeout, _SDMA_D2H_MIN_TIMEOUT_SECONDS),
                        flush_bar_writes=self._bar_write_dirty,
                    )
                self._bar_write_dirty = False
                return count
            self._flush_hdp_for_bar_read()
            return self._bar_memory.read_into(allocation.physical_address + allocation_offset, view)

    @_synchronized
    def read_va(self, va: int, nbytes: int) -> bytes:
        self._sync(SyncReason.HOST_READ)
        allocation, allocation_offset = self._access(va, nbytes)
        if nbytes == 0:
            return b""
        if self._should_use_sdma(nbytes):
            dest = bytearray(nbytes)
            with self._sdma_guard():
                sdma = self._prepare_sdma_transfer()
                sdma.copy_d2h_into(
                    va,
                    dest,
                    timeout=max(self._timeout, _SDMA_D2H_MIN_TIMEOUT_SECONDS),
                    flush_bar_writes=self._bar_write_dirty,
                )
            self._bar_write_dirty = False
            return bytes(dest)
        self._flush_hdp_for_bar_read()
        return self._bar_memory.read(allocation.physical_address + allocation_offset, nbytes)

    @_synchronized
    def is_capturing(self) -> bool:
        return self._capture is not None

    @_synchronized
    def graph_capture_begin(
        self, pool_first: int = 0, pool_second: int = 0, mode: int = 0
    ) -> StreamGraph:
        del mode
        self._ensure_usable()
        if (pool_first, pool_second) != (0, 0):
            msg = "shared graph pools are not supported; capture into a fresh pool"
            raise NotImplementedError(msg)
        if self._capture is not None:
            msg = "a graph capture is already in progress on this context"
            raise StreamCaptureError(msg)
        options = self._stream_options
        if options.verify or options.synchronous or not options.async_free:
            msg = (
                "graph capture needs asynchronous submission and free, and is unavailable in "
                "verify and synchronous modes"
            )
            raise StreamCaptureError(msg)
        graph = StreamGraph(self._next_graph_id)
        self._next_graph_id += 1
        with self._dispatch_guard():
            self._vector_controller().begin_capture(graph)
        self._capture = graph
        return graph

    @_synchronized
    def graph_capture_end(self, graph: StreamGraph) -> None:
        if self._capture is not graph:
            msg = "graph_capture_end does not match the capture in progress"
            raise StreamCaptureError(msg)
        controller = self._vector_controller()
        self._capture = None
        if graph.state is StreamGraphState.INVALID:
            controller.abort_capture(graph)
            self._release_graph(graph)
            msg = f"the capture was invalidated: {graph.invalid_reason}"
            raise StreamCaptureError(msg)

        def allocate(nbytes: int) -> tuple[int, int]:
            virtual_address = self.allocate(nbytes)
            graph.owned.append(virtual_address)
            return virtual_address, self._allocations[virtual_address].physical_address

        # Until the upload finishes, a free (for example from garbage collection inside the
        # upload) must still find this graph as the holder of the blocks it addresses.
        self._graphs.add(graph)
        try:
            # The upload is a host write into reused blocks; queued work may still use them.
            self._sync(SyncReason.HOST_WRITE)
            controller.end_capture(graph, allocate)
            self._bar_write_dirty = True
        except (OutOfMemoryError, ValueError):
            # Allocation and layout failures happen before any device write.
            self._release_graph(graph)
            raise
        except Exception:
            self._poisoned = True
            self._release_graph(graph)
            raise
        graph.state = StreamGraphState.READY

    @_synchronized
    def graph_replay(self, graph: StreamGraph) -> None:
        self._ensure_usable()
        if graph.state is not StreamGraphState.READY:
            msg = f"graph {graph.graph_id} cannot be replayed: it is {graph.state.value}"
            raise StreamCaptureError(msg)
        self._refuse_in_capture("graph replay")
        controller = self._vector_controller()
        with self._dispatch_guard():
            controller.replay(graph)
        if graph.error_word_virtual is not None:
            self._unchecked_graph_errors.append((graph, controller.record_event()))

    @_synchronized
    def graph_update_kernargs(
        self,
        graph: StreamGraph,
        launch_index: int,
        data: "ReadableBuffer",
        *,
        offset: int = 0,
    ) -> None:
        if not isinstance(graph, StreamGraph):
            msg = f"graph must be a StreamGraph, got {type(graph).__name__}"
            raise TypeError(msg)
        if isinstance(launch_index, bool) or not isinstance(launch_index, int):
            msg = f"launch_index must be an integer, got {type(launch_index).__name__}"
            raise TypeError(msg)
        if isinstance(offset, bool) or not isinstance(offset, int):
            msg = f"offset must be an integer, got {type(offset).__name__}"
            raise TypeError(msg)
        with _open_byte_view(data, writable=False) as view:
            nbytes = view.nbytes
            self._ensure_usable()
            if graph not in self._graphs or graph.state is not StreamGraphState.READY:
                msg = (
                    f"graph {graph.graph_id} kernargs can only be updated while ready on this "
                    f"context (state={graph.state.value})"
                )
                raise StreamCaptureError(msg)
            if not 0 <= launch_index < len(graph.launches):
                msg = (
                    f"launch_index {launch_index} out of range for graph with "
                    f"{len(graph.launches)} launch(es)"
                )
                raise IndexError(msg)
            if offset < 0:
                msg = f"offset must be nonnegative, got {offset}"
                raise ValueError(msg)
            launch = graph.launches[launch_index]
            slot_width = max(len(launch.kernargs), launch.kernel.kernarg_segment_size)
            if offset + nbytes > slot_width:
                msg = (
                    f"kernarg update [{offset}, {offset + nbytes}) exceeds launch {launch_index} "
                    f"kernarg size {slot_width}"
                )
                raise ValueError(msg)
            if launch_index >= len(graph.kernarg_offsets) or graph.kernarg_virtual == 0:
                msg = f"graph {graph.graph_id} has no uploaded kernarg allocation"
                raise StreamCaptureError(msg)
            self._sync(SyncReason.HOST_WRITE)
            target_va = graph.kernarg_virtual + graph.kernarg_offsets[launch_index] + offset
            allocation, allocation_offset = self._access(target_va, nbytes)
            if nbytes == 0:
                return
            payload: ReadableBuffer = data if isinstance(data, bytes) else view
            self._write_bar_coherent(
                allocation.physical_address + allocation_offset,
                payload,
                nbytes,
            )

    @_synchronized
    def graph_reset(self, graph: StreamGraph) -> None:
        if graph.state is StreamGraphState.RESET:
            return
        if self._closed or self._poisoned:
            graph.state = StreamGraphState.RESET
            return
        if graph is self._capture:
            self._capture = None
            controller = self._persistent_vector
            if controller is not None:
                controller.abort_capture(graph)
        self._release_graph(graph)

    @_synchronized
    def capture_error_word(self) -> object | None:
        graph = self._capture
        if graph is None:
            msg = "capture_error_word needs a capture in progress"
            raise StreamCaptureError(msg)
        return graph.error_word_owner

    @_synchronized
    def set_capture_error_word(self, va: int, owner: object) -> None:
        graph = self._capture
        if graph is None:
            msg = "set_capture_error_word needs a capture in progress"
            raise StreamCaptureError(msg)
        graph.error_word_virtual = va
        graph.error_word_owner = owner

    @_synchronized
    def graph_enable_debug_mode(self, graph: StreamGraph) -> None:
        graph.debug = True

    @_synchronized
    def graph_debug_dump(self, graph: StreamGraph, path: str) -> None:
        if not graph.debug:
            msg = "enable debug mode on the graph before calling debug_dump"
            raise StreamCaptureError(msg)
        report = {
            "graph_id": graph.graph_id,
            "state": graph.state.value,
            "launches": [
                {"label": launch.label, "kernel": launch.kernel_name, "sizes": list(launch.sizes)}
                for launch in graph.launches
            ],
            "image_bytes": graph.image_bytes,
            "kernarg_bytes": graph.kernarg_bytes,
            "command_bytes": graph.command_dwords * _DWORD_SIZE,
            "allocated_during_capture": len(graph.allocated),
            "referenced_allocations": len(graph.referenced),
            "frees_during_capture": graph.frees_during_capture,
            "held": sum(block.mapped_size for block in self._graph_held.get(graph, ())),
            "error_word": graph.error_word_virtual is not None,
        }
        with Path(path).open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=1)

    def _release_graph(self, graph: StreamGraph) -> None:
        self._graphs.discard(graph)
        graph.state = StreamGraphState.RESET
        graph.error_word_owner = None
        self._unchecked_graph_errors = [
            entry for entry in self._unchecked_graph_errors if entry[0] is not graph
        ]
        if self._poisoned:
            graph.owned.clear()
            self._graph_held.pop(graph, None)
            return
        for va in graph.owned:
            if va in self._allocations:
                self.free(va)
        graph.owned.clear()
        for allocation in self._graph_held.pop(graph, []):
            va = allocation.virtual_address
            holder = next((other for other in self._graphs if other.touches(va)), None)
            if holder is None and self._capture is not None and self._capture.touches(va):
                holder = self._capture
            if holder is not None:
                self._graph_held.setdefault(holder, []).append(allocation)
            else:
                self._cached.setdefault(allocation.mapped_size, []).append(allocation)

    def _release_graphs(self) -> None:
        if self._capture is not None:
            self.graph_reset(self._capture)
        for graph in tuple(self._graphs):
            self._release_graph(graph)

    @_synchronized
    def _close_at_exit(self) -> None:
        if self._closed or self._owner_pid != os.getpid():
            return
        reclaim_error: Exception | None = None
        if self._poisoned:
            self._reclaimed_at_exit.update(self._allocations)
        else:
            try:
                self._release_graphs()
                reclaimed = tuple(self._allocations)
                self._reclaimed_at_exit.update(reclaimed)
                for va in reclaimed:
                    if va in self._allocations:
                        self.free(va)
                self.empty_cache()
            except Exception as error:  # noqa: BLE001
                reclaim_error = error
                self._poisoned = True
                self._reclaimed_at_exit.update(self._allocations)
        try:
            self.close()
        except Exception as close_error:
            if reclaim_error is not None:
                raise reclaim_error from close_error
            raise
        if reclaim_error is not None:
            raise reclaim_error

    def _empty_cache_for_close(self, errors: list[Exception]) -> None:
        if self._poisoned:
            return
        # Leave the root entry fresh for the next process.
        try:
            self.empty_cache()
        except Exception as error:  # noqa: BLE001
            self._poisoned = True
            errors.append(error)

    def _restore_clocks(self, errors: list[Exception]) -> None:
        if not self._clocks_pinned:
            return
        self._clocks_pinned = False
        try:
            restore_amd_default_clocks(self._session, self._discovery, bars=self._bars)
        except Exception as error:  # noqa: BLE001
            errors.append(error)

    def _restore_scratch_reg5(self, errors: list[Exception]) -> None:
        saved = self._saved_scratch_reg5
        if saved is None or self._poisoned:
            return
        self._saved_scratch_reg5 = None
        try:
            _write_scratch_reg5(self._session, self._discovery, self._bars, saved)
        except Exception as error:  # noqa: BLE001
            self._poisoned = True
            errors.append(error)

    def _close_engines(self, errors: list[Exception]) -> None:
        controller = self._persistent_vector
        if controller is not None:
            try:
                controller.close(timeout=self._timeout)
            except Exception as error:  # noqa: BLE001
                self._poisoned = True
                errors.append(error)
        sdma = self._sdma
        if (
            sdma is not None
            and not self._poisoned
            and not sdma.quarantined
            and (controller is None or not getattr(controller, "quarantined", False))
        ):
            try:
                sdma.close()
            except Exception as error:  # noqa: BLE001
                self._poisoned = True
                errors.append(error)

    @_synchronized
    def close(self) -> None:
        if self._closed:
            return
        if self._owner_pid != os.getpid():
            raise MemoryContextForkedError
        if not self._poisoned:
            self._release_graphs()
        if self._allocations and not self._poisoned:
            raise MemoryContextLiveAllocationsError(len(self._allocations))
        # Does not wait for the thread: a read in progress is waiting for the lock held here.
        publisher, self._publisher = self._publisher, None
        if publisher is not None:
            publisher.stop()
        errors: list[Exception] = []
        self._empty_cache_for_close(errors)
        self._close_engines(errors)
        self._restore_clocks(errors)
        self._restore_scratch_reg5(errors)
        try:
            self._session.close()
        except Exception as error:  # noqa: BLE001
            errors.append(error)
        finally:
            self._closed = True
            with _live_contexts_lock:
                _live_contexts.discard(self)
            device_lock = self._device_lock
            self._device_lock = None
            if device_lock is not None:
                try:
                    device_lock.release(clean=not self._poisoned and not errors)
                except OSError as lock_error:
                    errors.append(lock_error)
        if errors:
            raise MemoryContextCloseError(tuple(errors)) from errors[0]


def _close_live_contexts() -> None:
    with _live_contexts_lock:
        contexts = tuple(_live_contexts)
    for context in contexts:
        try:
            context._close_at_exit()  # noqa: SLF001
        except Exception as error:  # noqa: BLE001
            warnings.warn(
                f"Could not close Chestnut memory context at exit: {error}",
                RuntimeWarning,
                stacklevel=2,
            )


def _forget_inherited_contexts() -> None:
    # Reinitialize instead of acquiring the inherited lock in a forked child.
    global _live_contexts, _live_contexts_lock  # noqa: PLW0603
    # Another thread of the parent (the telemetry thread, reading for a viewer) may have
    # held a context's lock at the fork. That thread does not exist here, so the lock would
    # never be released, and the child would hang where it should be told it was forked.
    for context in tuple(_live_contexts):
        context._lock = threading.RLock()  # noqa: SLF001
    _live_contexts = WeakSet()
    _live_contexts_lock = threading.RLock()


atexit.register(_close_live_contexts)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_inherited_contexts)


__all__ = [
    "AllocationNotFoundError",
    "MemoryAccessBoundsError",
    "MemoryContext",
    "MemoryContextCleanupError",
    "MemoryContextCloseError",
    "MemoryContextClosedError",
    "MemoryContextDeviceNotFoundError",
    "MemoryContextError",
    "MemoryContextFlushError",
    "MemoryContextForkedError",
    "MemoryContextLiveAllocationsError",
    "MemoryContextPoisonedError",
    "StreamCaptureError",
    "StreamGraphIndexError",
]
