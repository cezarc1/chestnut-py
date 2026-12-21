import contextlib
import struct
import time
from dataclasses import dataclass
from time import monotonic, sleep
from typing import TYPE_CHECKING

from chestnut_runtime.amd_custom import (
    AMD_CUSTOM_LOCAL_THREAD_CHOICES,
    AMD_CUSTOM_MAX_GRID_X,
    AMD_CUSTOM_MAX_GRID_YZ,
    AMD_CUSTOM_MAX_IMAGE_BYTES,
    AMD_CUSTOM_MAX_LDS_BYTES,
    AMD_CUSTOM_MAX_LOCAL_THREADS,
    AmdCustomLaunchSpec,
    resolve_custom_launch_dimensions,
    validate_custom_launch_spec,
)
from chestnut_runtime.amd_gemv import (
    GEMV_KERNARG_SIZE,
    GEMV_LDS_BYTES,
    AmdGemvSpec,
    gemv_kernargs,
    gemv_launch,
    validate_gemv_spec,
)
from chestnut_runtime.amd_generic import (
    AMD_GENERIC_KERNARG_SIZE,
    AmdGenericSpec,
    generic_global_threads,
    generic_kernargs,
    validate_generic_spec,
)
from chestnut_runtime.amd_hdp import encode_hdp_flush_barrier
from chestnut_runtime.amd_im2col import (
    AMD_IM2COL_KERNARG_SIZE,
    AMD_IM2COL_LDS_BYTES,
    AmdIm2ColAnySpec,
    im2col_kernargs,
    im2col_launch,
    validate_im2col_spec,
)
from chestnut_runtime.amd_matmul import (
    FP32_MATMUL_KERNARG_SIZE,
    FP32_MATMUL_LDS_BYTES,
    WMMA_MATMUL_KERNARG_SIZE,
    WMMA_MATMUL_LDS_BYTES,
    AmdFp32MatmulSpec,
    AmdWmmaMatmulSpec,
    fp32_matmul_kernargs,
    fp32_matmul_launch,
    validate_fp32_matmul_spec,
    validate_wmma_matmul_spec,
    wmma_matmul_kernargs,
    wmma_matmul_launch,
)
from chestnut_runtime.amd_page_tables import PAGE_TABLE_SIZE
from chestnut_runtime.amd_pm4 import (
    _INDIRECT_BUFFER_MAX_DWORDS,
    DispatchSpec,
    SubmissionPlan,
    encode_cs_partial_flush,
    encode_dispatch,
    encode_full_acquire_mem,
    encode_gpu_timestamp,
    encode_indirect_buffer,
    encode_nop,
    encode_timed_dispatch,
    write_ring,
)
from chestnut_runtime.amd_queue import (
    _DWORD_SIZE,
    _U32_MAX,
    _WPTR_OFFSET,
    AMD_QUEUE_VIRTUAL_ADDRESS,
    AmdQueueController,
    AmdQueueStateError,
    _QueueMapping,
    _QueueResources,
    _validate_timeout,
    not_observed_error,
)
from chestnut_runtime.amd_reduce import (
    AMD_REDUCE_KERNARG_SIZE,
    AMD_REDUCE_LDS_BYTES,
    AmdReduceSpec,
    reduce_kernargs,
    reduce_launch,
    validate_reduce_spec,
)
from chestnut_runtime.amd_rows_matmul import (
    ROWS_MATMUL_KERNARG_SIZE,
    ROWS_MATMUL_LDS_BYTES,
    AmdRowsMatmulSpec,
    rows_matmul_kernargs,
    rows_matmul_launch,
    validate_rows_matmul_spec,
)
from chestnut_runtime.amd_scan import (
    AMD_COMPACT_KERNARG_SIZE,
    AMD_SCAN_KERNARG_SIZE,
    AMD_SCAN_LDS_BYTES,
    AmdCompactSpec,
    AmdScanSpec,
    compact_kernargs,
    compact_launch,
    scan_kernargs,
    scan_launch,
    validate_compact_spec,
    validate_scan_spec,
)
from chestnut_runtime.amd_scatter import (
    AMD_SCATTER_KERNARG_SIZE,
    AMD_SCATTER_MAX_LDS_BYTES,
    AmdScatterSpec,
    scatter_kernargs,
    scatter_launch,
    validate_scatter_spec,
)
from chestnut_runtime.amd_sort import (
    AMD_SORT_KERNARG_SIZE,
    AMD_SORT_LDS_BYTES,
    AmdSortSpec,
    sort_kernargs,
    sort_launch,
    validate_sort_spec,
)
from chestnut_runtime.amd_stream import (
    AMD_STREAM_ARENA_SIZE,
    AMD_STREAM_KERNARG_SLOT_COUNT,
    AMD_STREAM_KERNARG_SLOT_SIZE,
    CommandArena,
    KernargRing,
)
from chestnut_runtime.amd_vector import (
    _EXPLICIT_KERNARG_SIZE,
    _LOCAL_THREADS,
    AmdElementwiseDType,
    AmdElementwiseOperation,
    AmdElementwiseResult,
    AmdMatmulSpec,
    AmdRandomSpec,
    _elementwise_global_threads,
    _elementwise_kernargs,
    _validate_elementwise_arguments,
)
from chestnut_runtime.completion_backoff import CompletionBackoff
from chestnut_runtime.stream_graph import RecordedLaunch, StreamGraph
from chestnut_runtime.stream_options import StreamOptions
from chestnut_runtime.stream_stats import StreamCounters, SyncReason
from chestnut_runtime.stream_trace import (
    LaunchRecord,
    StreamFaultSnapshot,
    StreamTrace,
    current_label,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from chestnut_pci.mmio import MmioRegion
    from chestnut_runtime.amd_compiler import AmdKernelImage
    from chestnut_runtime.amd_discovery import IpInstance
    from chestnut_runtime.amd_mapping import ScratchCarveOut
    from chestnut_runtime.amd_page_tables import PageTableMemory
    from chestnut_runtime.amd_vector import AmdConvSpec
    from chestnut_runtime.memory import TLSFAllocator

AMD_PERSISTENT_VECTOR_IMAGE_CAPACITY = 2048 * PAGE_TABLE_SIZE
AMD_PERSISTENT_VECTOR_IMAGE_SLOT_COUNT = 64
AMD_PERSISTENT_VECTOR_IMAGE_SLOT_SIZE = (
    AMD_PERSISTENT_VECTOR_IMAGE_CAPACITY // AMD_PERSISTENT_VECTOR_IMAGE_SLOT_COUNT
)
# Non-AQL PM4 rings hang on wrap, so the queue recycles when full.
AMD_PERSISTENT_VECTOR_RING_SIZE = 1 << 20

_RING_DWORD_COUNT = AMD_PERSISTENT_VECTOR_RING_SIZE // _DWORD_SIZE
_U64_LIMIT = 1 << 64
_INDIRECT_BUFFER_DWORDS = 4
_DISPATCH_DIMS = 3
_LOCAL_THREAD_CHOICES = AMD_CUSTOM_LOCAL_THREAD_CHOICES
_TRACE_SLOTS = 4096
_TIMESTAMP_PAIR_BYTES = 16
_RECENT_LAUNCHES = 256
_DEFAULT_TIMEOUT_SECONDS = 1.0
_GRAPH_IMAGE_ALIGNMENT = 256
_GRAPH_KERNARG_ALIGNMENT = 64
_GRAPH_SCRATCH_BYTES = 64


@dataclass(frozen=True, slots=True)
class _PersistentQueue:
    owned: _QueueResources
    ring_physical_address: int
    wptr_physical_address: int
    completion_physical_address: int
    image_physical_address: int
    kernarg_physical_address: int
    doorbell_bar2_byte_offset: int
    arena_physical_address: int = 0
    timestamp_physical_address: int = 0


@dataclass(frozen=True, slots=True)
class _PreparedDispatch:
    spec: DispatchSpec
    kernargs: bytes
    image_offset: int
    submission: SubmissionPlan
    kernarg_offset: int


_COMPLETION_LABEL = "PM4 dispatch completion"
_BACKOFF = CompletionBackoff()


@dataclass(frozen=True, slots=True)
class _ReplayInFlight:
    graph: StreamGraph
    value: int
    submitted_at: float
    # False when other work was queued ahead of it: the wait then covers more than the graph.
    alone: bool


class AmdPersistentVectorController(AmdQueueController):
    ring_size = AMD_PERSISTENT_VECTOR_RING_SIZE

    def __init__(  # noqa: PLR0913
        self,
        memory: "PageTableMemory",
        carve_out: "ScratchCarveOut",
        *,
        root_physical_address: int,
        gc: "IpInstance",
        nbif: "IpInstance",
        vram: "MmioRegion",
        doorbell: "MmioRegion",
        mmio: "MmioRegion",
        mm_flush: "Callable[[], None]",
        mc_base: int = 0,
        gc_flush: "Callable[[], None] | None" = None,
        virtual_address: int = AMD_QUEUE_VIRTUAL_ADDRESS,
        allocator: "TLSFAllocator | None" = None,
        counters: StreamCounters | None = None,
        options: StreamOptions | None = None,
    ) -> None:
        super().__init__(
            memory,
            carve_out,
            root_physical_address=root_physical_address,
            gc=gc,
            nbif=nbif,
            vram=vram,
            doorbell=doorbell,
            mmio=mmio,
            mm_flush=mm_flush,
            mc_base=mc_base,
            gc_flush=gc_flush,
            virtual_address=virtual_address,
            allocator=allocator,
        )
        self._owned: _QueueResources | None = None
        self._queue: _PersistentQueue | None = None
        self._closed = False
        self._unsafe = False
        self._wptr = 0
        self._next_completion_value = 1
        self._pending_completion: int | None = None
        self._image_slots: dict[AmdKernelImage, int] = {}
        self._resident_images: set[AmdKernelImage] = set()
        self.counters = StreamCounters() if counters is None else counters
        self.options = (StreamOptions() if options is None else options).effective()
        self._mappings_dirty = True
        self._sdma_gl2_dirty = False
        self._completed_floor = 0
        self._submitted_value = 0
        self._kernargs = self._new_kernarg_ring()
        self._batching = self.options.batch_dispatches > 1
        kernarg_bytes = _align(
            self._kernargs.slot_count * self._kernargs.slot_size, PAGE_TABLE_SIZE
        )
        self._arena = CommandArena(
            self._kernargs.base_virtual + kernarg_bytes,
            0,
            AMD_STREAM_ARENA_SIZE,
        )
        self._batch_words: list[int] = []
        self._batch_kernargs: list[tuple[int, bytes]] = []
        self._batch_count = 0
        self.trace = StreamTrace() if self.options.trace else None
        self._timestamps_virtual = self._arena.base_virtual + self._arena.size
        self._recent: dict[int, LaunchRecord] = {}
        self._capture: StreamGraph | None = None
        self._replay_in_flight: _ReplayInFlight | None = None

    def _select_image_offset(self, kernel: "AmdKernelImage") -> int:
        slot = self._image_slots.get(kernel)
        if slot is not None:
            return slot * AMD_PERSISTENT_VECTOR_IMAGE_SLOT_SIZE
        if len(self._image_slots) >= AMD_PERSISTENT_VECTOR_IMAGE_SLOT_COUNT:
            self._recycle()
        slot = len(self._image_slots)
        self._image_slots[kernel] = slot
        return slot * AMD_PERSISTENT_VECTOR_IMAGE_SLOT_SIZE

    def _new_kernarg_ring(self) -> KernargRing:
        base = self._queue_end_virtual_address + AMD_PERSISTENT_VECTOR_IMAGE_CAPACITY
        if self.options.async_submit:
            return KernargRing(base, 0, AMD_STREAM_KERNARG_SLOT_COUNT, AMD_STREAM_KERNARG_SLOT_SIZE)
        return KernargRing(base, 0, 1, PAGE_TABLE_SIZE)

    def _dispatch_spec(  # noqa: PLR0913
        self,
        kernel: "AmdKernelImage",
        global_threads: int,
        image_offset: int,
        kernarg_virtual: int,
        local_threads: int = _LOCAL_THREADS,
        *,
        global_size: tuple[int, int, int] | None = None,
        local_size: tuple[int, int, int] | None = None,
    ) -> DispatchSpec:
        return DispatchSpec(
            program_base=self._queue_end_virtual_address + image_offset,
            entry_point=kernel.entry_point,
            kernarg_address=kernarg_virtual,
            completion_address=self._completion_virtual_address,
            rsrc1=kernel.rsrc1,
            rsrc2=kernel.rsrc2,
            rsrc3=kernel.rsrc3,
            global_size=(global_threads, 1, 1) if global_size is None else global_size,
            local_size=(local_threads, 1, 1) if local_size is None else local_size,
            wave32=kernel.wave32,
            completion_value=self._next_completion_value,
        )

    def _prepare_dispatch(  # noqa: PLR0913
        self,
        kernel: "AmdKernelImage",
        kernargs: bytes,
        global_threads: int,
        image_offset: int,
        local_threads: int = _LOCAL_THREADS,
        *,
        global_size: tuple[int, int, int] | None = None,
        local_size: tuple[int, int, int] | None = None,
    ) -> _PreparedDispatch:
        if self._next_completion_value > _U32_MAX:
            msg = "AMD persistent completion counter would wrap its nonzero u32 values"
            raise AmdQueueStateError(msg)
        provisional = self._dispatch_spec(
            kernel,
            global_threads,
            image_offset,
            self._kernargs.base_virtual,
            local_threads,
            global_size=global_size,
            local_size=local_size,
        )
        dword_count = len(self._encode_commands(provisional))
        if self._wptr + dword_count >= _U64_LIMIT:
            msg = "AMD persistent ring write pointer would wrap u64"
            raise AmdQueueStateError(msg)
        remaining_dwords = _RING_DWORD_COUNT - self._wptr % _RING_DWORD_COUNT
        if self._wptr > 0 and (
            self._wptr % _RING_DWORD_COUNT == 0 or remaining_dwords < dword_count
        ):
            self._recycle()
            image_offset = self._select_image_offset(kernel)
        blocking = self._kernargs.blocking_value()
        if blocking is not None and blocking > self._completed_floor:
            self._wait_for(blocking, SyncReason.KERNARG_REUSE)
        kernarg_virtual, kernarg_offset = self._kernargs.reserve(self._next_completion_value)
        spec = self._dispatch_spec(
            kernel,
            global_threads,
            image_offset,
            kernarg_virtual,
            local_threads,
            global_size=global_size,
            local_size=local_size,
        )
        commands = self._encode_commands(spec)
        submission = write_ring(commands, ring_dwords=_RING_DWORD_COUNT, wptr=self._wptr)
        if len(submission.ring_writes) != 1:
            msg = "AMD persistent dispatch would split at the ring boundary"
            raise AmdQueueStateError(msg)
        return _PreparedDispatch(
            spec=spec,
            kernargs=kernargs,
            image_offset=image_offset,
            submission=submission,
            kernarg_offset=kernarg_offset,
        )

    def _start(self) -> _PersistentQueue:
        resources = self._new_resources()
        try:
            pages = self._allocate_queue_pages(resources)
            image_physical = self._allocate(
                resources, AMD_PERSISTENT_VECTOR_IMAGE_CAPACITY, PAGE_TABLE_SIZE
            )
            kernarg_bytes = _align(
                self._kernargs.slot_count * self._kernargs.slot_size, PAGE_TABLE_SIZE
            )
            kernarg_physical = self._allocate(resources, kernarg_bytes, PAGE_TABLE_SIZE)
            arena_bytes = self._arena.size if self._batching else 0
            arena_physical = (
                self._allocate(resources, arena_bytes, PAGE_TABLE_SIZE) if arena_bytes else 0
            )
            timestamp_bytes = _TRACE_SLOTS * _TIMESTAMP_PAIR_BYTES if self.trace else 0
            timestamp_physical = (
                self._allocate(resources, timestamp_bytes, PAGE_TABLE_SIZE)
                if timestamp_bytes
                else 0
            )
            image_virtual = self._queue_end_virtual_address
            plan = self._open_queue(
                resources,
                pages,
                extra_mappings=(
                    _QueueMapping(
                        image_virtual,
                        image_physical,
                        page_count=AMD_PERSISTENT_VECTOR_IMAGE_CAPACITY // PAGE_TABLE_SIZE,
                    ),
                    _QueueMapping(
                        self._kernargs.base_virtual,
                        kernarg_physical,
                        page_count=kernarg_bytes // PAGE_TABLE_SIZE,
                    ),
                    _QueueMapping(
                        self._arena.base_virtual,
                        arena_physical,
                        page_count=arena_bytes // PAGE_TABLE_SIZE,
                    ),
                    _QueueMapping(
                        self._timestamps_virtual,
                        timestamp_physical,
                        page_count=timestamp_bytes // PAGE_TABLE_SIZE,
                    ),
                ),
            )
        except Exception:
            self._owned = resources
            self._queue = None
            self._unsafe = True
            raise

        queue = _PersistentQueue(
            owned=resources,
            ring_physical_address=pages.ring_physical_address,
            wptr_physical_address=pages.wptr_physical_address,
            completion_physical_address=pages.completion_physical_address,
            image_physical_address=image_physical,
            kernarg_physical_address=kernarg_physical,
            doorbell_bar2_byte_offset=plan.doorbell_bar2_byte_offset,
            arena_physical_address=arena_physical,
            timestamp_physical_address=timestamp_physical,
        )
        self._owned = resources
        self._queue = queue
        return queue

    def _submit(self, queue: _PersistentQueue, submission: SubmissionPlan) -> int:
        flush = self._gc_flush
        if flush is None:
            msg = "AMD persistent dispatch requires a GC visibility flush"
            raise AmdQueueStateError(msg)
        if not self.options.in_stream_visibility or self._mappings_dirty:
            if self.options.host_flush_requires_idle and self._submitted_value > (
                self._completed_floor
            ):
                # The idle-gated flush refuses a busy CP; drain sent work first.
                self._wait_for(self._submitted_value, SyncReason.MAPPING_CHANGE)
            flush()
            self._mappings_dirty = False
            self.counters.host_flushes += 1
            self.counters.tlb_flushes += 1
        return self._write_submission(
            submission,
            queue.ring_physical_address,
            queue.wptr_physical_address,
            queue.doorbell_bar2_byte_offset,
        )

    @property
    def quarantined(self) -> bool:
        return self._unsafe

    def _ensure_open(self) -> None:
        if self._closed:
            msg = "AMD persistent vector controller is closed"
            raise AmdQueueStateError(msg)
        if self._unsafe:
            msg = "AMD persistent vector controller is quarantined after a lifecycle failure"
            raise AmdQueueStateError(msg)

    def _last_token(self) -> int:
        return self._next_completion_value - 1

    def _validate_event_token(self, token: int) -> None:
        if (
            isinstance(token, bool)
            or not isinstance(token, int)
            or not 0 <= token <= self._last_token()
        ):
            msg = f"event token must be in [0, {self._last_token()}], got {token!r}"
            raise ValueError(msg)

    def synchronize(self, *, timeout: float = _DEFAULT_TIMEOUT_SECONDS) -> None:
        _validate_timeout(timeout)
        self._ensure_open()
        self._flush_batch()
        pending = self._pending_completion
        if pending is None:
            return
        queue = self._queue
        if queue is None:
            self._unsafe = True
            msg = "AMD persistent completion has no owning queue"
            raise AmdQueueStateError(msg)
        try:
            self._poll_completion(queue.completion_physical_address, pending, timeout)
        except Exception:
            self._unsafe = True
            raise
        self._pending_completion = None
        self._completed_floor = max(self._completed_floor, pending)
        self._resolve_trace(queue)

    def _resolve_trace(self, queue: _PersistentQueue) -> None:
        trace = self.trace
        if trace is None:
            return
        oldest = self._last_token() - _TRACE_SLOTS
        values = [
            value for value in trace.unresolved_values() if oldest < value <= self._completed_floor
        ]
        if not values:
            return
        data = self._vram.read(
            queue.timestamp_physical_address, _TRACE_SLOTS * _TIMESTAMP_PAIR_BYTES
        )
        ticks = {}
        for value in values:
            offset = (value % _TRACE_SLOTS) * _TIMESTAMP_PAIR_BYTES
            start, end = struct.unpack_from("<QQ", data, offset)
            ticks[value] = (start, end)
        trace.resolve(ticks)

    def _record_launch(self, value: int, kernel_name: str, sizes: tuple[int, ...]) -> None:
        record = LaunchRecord(
            timeline_value=value,
            label=current_label() or kernel_name,
            kernel=kernel_name,
            sizes=sizes,
            batch_id=self.counters.batches + 1 if self._batching else self.counters.launches,
            host_submit_ns=time.perf_counter_ns(),
        )
        self._recent[value] = record
        self._recent.pop(value - _RECENT_LAUNCHES, None)
        if self.trace is not None:
            self.trace.append(record)

    def fault_snapshot(self) -> StreamFaultSnapshot:
        queue = self._queue
        completed = self._completed_floor
        read_pointer = None
        if queue is not None:
            with contextlib.suppress(Exception):
                completed = max(completed, self._vram.read_u32(queue.completion_physical_address))
            with contextlib.suppress(Exception):
                read_pointer = int.from_bytes(
                    self._vram.read(queue.wptr_physical_address - _WPTR_OFFSET, 8), "little"
                )
        return StreamFaultSnapshot(
            last_completed_value=completed,
            pending_launch=self._recent.get(completed + 1),
            ring_read_pointer=read_pointer,
            ring_write_pointer=self._wptr,
        )

    def _poll_completion(self, physical_address: int, value: int, timeout: float) -> None:
        replay = self._replay_in_flight
        # Work queued behind a replay finishes no earlier than the replay does.
        duration = None if replay is None or value < replay.value else replay.graph.replay_seconds
        deadline = monotonic() + timeout
        watched = False
        while True:
            observed = self._vram.read_u32(physical_address)
            self.counters.completion_polls += 1
            if observed >= value:
                break
            watched = True
            now = monotonic()
            if now >= deadline:
                raise not_observed_error(_COMPLETION_LABEL, value, timeout, observed)
            if replay is None or duration is None or observed >= replay.value:
                # No timed replay is still running, and nothing says how long other work takes.
                continue
            delay = _BACKOFF.delay(now=now, started_at=replay.submitted_at, duration=duration)
            if delay > 0:
                sleep(min(delay, deadline - now))
        self._completed_floor = max(self._completed_floor, observed)
        if replay is None or observed < replay.value:
            return
        self._replay_in_flight = None
        # Only a wait that watched the replay finish, with nothing queued around it,
        # says how long the graph takes.
        if watched and replay.alone and value == replay.value:
            replay.graph.replay_seconds = _BACKOFF.learn(
                replay.graph.replay_seconds, monotonic() - replay.submitted_at
            )

    def completed_value(self) -> int:
        self._ensure_open()
        queue = self._queue
        if queue is not None and self._completed_floor < self._last_token():
            try:
                observed = self._vram.read_u32(queue.completion_physical_address)
            except Exception:
                self._unsafe = True
                raise
            self._completed_floor = max(self._completed_floor, observed)
        return self._completed_floor

    def _wait_for(
        self, value: int, reason: SyncReason, timeout: float = _DEFAULT_TIMEOUT_SECONDS
    ) -> None:
        if value <= self._completed_floor:
            return
        if value > self._submitted_value:
            self._flush_batch()
        queue = self._queue
        if queue is None:
            self._unsafe = True
            msg = "AMD persistent completion has no owning queue"
            raise AmdQueueStateError(msg)
        started = time.perf_counter()
        try:
            self._poll_completion(queue.completion_physical_address, value, timeout)
        except Exception:
            self._unsafe = True
            raise
        finally:
            self.counters.record_sync(reason, time.perf_counter() - started)
        if self._pending_completion is not None and self._pending_completion <= value:
            self._pending_completion = None

    def mark_mappings_changed(self) -> None:
        self._mappings_dirty = True

    def mark_sdma_write(self) -> None:
        self._sdma_gl2_dirty = True

    def _encode_commands(self, spec: DispatchSpec) -> tuple[int, ...]:
        if self.options.in_stream_visibility:
            barrier = encode_hdp_flush_barrier(self._nbif)
        elif self._sdma_gl2_dirty:
            # SDMA0 writes bypass GL2 (wr_l2_policy=3); drain prior waves before GL2 invalidation.
            barrier = (*encode_cs_partial_flush(), *encode_full_acquire_mem())
        else:
            barrier = ()
        return (*barrier, *self._ordered_dispatch(spec))

    def _ordered_dispatch(self, spec: DispatchSpec) -> tuple[int, ...]:
        if self.trace is not None:
            slot = (
                self._timestamps_virtual
                + (spec.completion_value % _TRACE_SLOTS) * _TIMESTAMP_PAIR_BYTES
            )
            body = encode_timed_dispatch(spec, start_address=slot, end_address=slot + 8)
        else:
            body = encode_dispatch(spec)
        if self.options.async_submit:
            # Consecutive compute waves on this non-AQL PM4 queue overlap without CS_PARTIAL_FLUSH.
            return (*encode_cs_partial_flush(), *body)
        return body

    def _wait_before_submit(self, timeout: float) -> None:
        started = time.perf_counter()
        try:
            self.synchronize(timeout=timeout)
        finally:
            self.counters.record_sync(SyncReason.SUBMIT, time.perf_counter() - started)

    def query(self) -> bool:
        self._ensure_open()
        self._flush_batch()
        pending = self._pending_completion
        if pending is None:
            return True
        queue = self._queue
        if queue is None:
            self._unsafe = True
            msg = "AMD persistent completion query has no owning queue"
            raise AmdQueueStateError(msg)
        try:
            complete = self._vram.read_u32(queue.completion_physical_address) >= pending
        except Exception:
            self._unsafe = True
            raise
        if complete:
            self._pending_completion = None
            self._completed_floor = max(self._completed_floor, pending)
        return complete

    def record_event(self) -> int:
        self._ensure_open()
        return self._last_token()

    def event_query(self, token: int) -> bool:
        self._ensure_open()
        self._validate_event_token(token)
        if token > self._submitted_value:
            self._flush_batch()
        return token <= self.completed_value()

    def event_wait(self, token: int, *, timeout: float = _DEFAULT_TIMEOUT_SECONDS) -> None:
        _validate_timeout(timeout)
        self._ensure_open()
        self._validate_event_token(token)
        self._wait_for(token, SyncReason.EVENT, timeout)

    def execute_elementwise(  # noqa: PLR0913, PLR0917
        self,
        kernel: "AmdKernelImage",
        operation: AmdElementwiseOperation,
        input_a_va: int,
        input_b_va: int | None,
        output_va: int,
        element_count: int,
        *,
        alpha: float = 1.0,
        matmul_spec: AmdMatmulSpec | None = None,
        conv_spec: "AmdConvSpec | None" = None,
        dtype: AmdElementwiseDType = AmdElementwiseDType.FP32,
        random_spec: AmdRandomSpec | None = None,
        timeout: float = _DEFAULT_TIMEOUT_SECONDS,
        wait: bool = True,
    ) -> AmdElementwiseResult:
        _validate_timeout(timeout)
        self._ensure_open()
        if not isinstance(wait, bool):
            msg = f"wait must be a bool, got {type(wait).__name__}"
            raise TypeError(msg)
        if not self.options.async_submit:
            self._wait_before_submit(timeout)
        effective_input_b_va = _validate_elementwise_arguments(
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
        self._validate_kernel(kernel, label="vector-add", min_kernarg=_EXPLICIT_KERNARG_SIZE)
        kernargs = _elementwise_kernargs(
            kernel,
            input_a_va=input_a_va,
            input_b_va=effective_input_b_va,
            output_va=output_va,
            element_count=element_count,
            alpha=alpha,
            random_spec=random_spec,
        )
        spec, wptr, queue = self._submit_kernel(
            kernel,
            kernargs,
            _elementwise_global_threads(operation, element_count),
            wait=wait,
            timeout=timeout,
            kernel_name=operation.name,
            sizes=(element_count,),
        )
        return AmdElementwiseResult(
            operation=operation,
            element_count=element_count,
            dispatch=spec,
            wptr=wptr,
            remaining_table_physical_addresses=queue.owned.manager.table_physical_addresses,
        )

    def execute_generic(
        self,
        kernel: "AmdKernelImage",
        spec: AmdGenericSpec,
        *,
        timeout: float = _DEFAULT_TIMEOUT_SECONDS,
        wait: bool = True,
        validated: bool = False,
    ) -> DispatchSpec:
        _validate_timeout(timeout)
        self._ensure_open()
        if not isinstance(wait, bool):
            msg = f"wait must be a bool, got {type(wait).__name__}"
            raise TypeError(msg)
        if not self.options.async_submit:
            self._wait_before_submit(timeout)
        if not validated:
            validate_generic_spec(spec)
        self._validate_kernel(kernel, label="generic", min_kernarg=AMD_GENERIC_KERNARG_SIZE)
        dispatch, _wptr, _queue = self._submit_kernel(
            kernel,
            generic_kernargs(kernel, spec),
            generic_global_threads(spec),
            wait=wait,
            timeout=timeout,
            kernel_name=spec.operation.name,
            sizes=spec.sizes,
        )
        return dispatch

    def execute_wmma_matmul(
        self,
        kernel: "AmdKernelImage",
        spec: AmdWmmaMatmulSpec,
        *,
        timeout: float = _DEFAULT_TIMEOUT_SECONDS,
        wait: bool = True,
        validated: bool = False,
    ) -> DispatchSpec:
        _validate_timeout(timeout)
        self._ensure_open()
        if not isinstance(wait, bool):
            msg = f"wait must be a bool, got {type(wait).__name__}"
            raise TypeError(msg)
        if not self.options.async_submit:
            self._wait_before_submit(timeout)
        if not validated:
            validate_wmma_matmul_spec(spec)
        self._validate_kernel(
            kernel,
            label="WMMA matmul",
            min_kernarg=WMMA_MATMUL_KERNARG_SIZE,
            lds_bytes=WMMA_MATMUL_LDS_BYTES,
        )
        global_threads, local_threads = wmma_matmul_launch(spec)
        dispatch, _wptr, _queue = self._submit_kernel(
            kernel,
            wmma_matmul_kernargs(kernel, spec),
            global_threads,
            wait=wait,
            timeout=timeout,
            kernel_name="WMMA_MATMUL",
            sizes=(spec.batch, spec.m, spec.n, spec.k),
            local_threads=local_threads,
        )
        return dispatch

    def execute_gemv(
        self,
        kernel: "AmdKernelImage",
        spec: AmdGemvSpec,
        *,
        timeout: float = _DEFAULT_TIMEOUT_SECONDS,
        wait: bool = True,
        validated: bool = False,
    ) -> DispatchSpec:
        _validate_timeout(timeout)
        self._ensure_open()
        if not isinstance(wait, bool):
            msg = f"wait must be a bool, got {type(wait).__name__}"
            raise TypeError(msg)
        if not self.options.async_submit:
            self._wait_before_submit(timeout)
        if not validated:
            validate_gemv_spec(spec)
        self._validate_kernel(
            kernel, label="GEMV", min_kernarg=GEMV_KERNARG_SIZE, lds_bytes=GEMV_LDS_BYTES
        )
        global_threads, local_threads = gemv_launch(spec)
        dispatch, _wptr, _queue = self._submit_kernel(
            kernel,
            gemv_kernargs(kernel, spec),
            global_threads,
            wait=wait,
            timeout=timeout,
            kernel_name="GEMV",
            sizes=(spec.n, spec.k),
            local_threads=local_threads,
        )
        return dispatch

    def execute_rows_matmul(
        self,
        kernel: "AmdKernelImage",
        spec: AmdRowsMatmulSpec,
        *,
        timeout: float = _DEFAULT_TIMEOUT_SECONDS,
        wait: bool = True,
        validated: bool = False,
    ) -> DispatchSpec:
        _validate_timeout(timeout)
        self._ensure_open()
        if not isinstance(wait, bool):
            msg = f"wait must be a bool, got {type(wait).__name__}"
            raise TypeError(msg)
        if not self.options.async_submit:
            self._wait_before_submit(timeout)
        if not validated:
            validate_rows_matmul_spec(spec)
        self._validate_kernel(
            kernel,
            label="rows matmul",
            min_kernarg=ROWS_MATMUL_KERNARG_SIZE,
            lds_bytes=ROWS_MATMUL_LDS_BYTES,
        )
        global_threads, local_threads = rows_matmul_launch(spec)
        dispatch, _wptr, _queue = self._submit_kernel(
            kernel,
            rows_matmul_kernargs(kernel, spec),
            global_threads,
            wait=wait,
            timeout=timeout,
            kernel_name="ROWS_MATMUL",
            sizes=(spec.m, spec.n, spec.k),
            local_threads=local_threads,
        )
        return dispatch

    def execute_fp32_matmul(
        self,
        kernel: "AmdKernelImage",
        spec: AmdFp32MatmulSpec,
        *,
        timeout: float = _DEFAULT_TIMEOUT_SECONDS,
        wait: bool = True,
        validated: bool = False,
    ) -> DispatchSpec:
        _validate_timeout(timeout)
        self._ensure_open()
        if not isinstance(wait, bool):
            msg = f"wait must be a bool, got {type(wait).__name__}"
            raise TypeError(msg)
        if not self.options.async_submit:
            self._wait_before_submit(timeout)
        if not validated:
            validate_fp32_matmul_spec(spec)
        self._validate_kernel(
            kernel,
            label="FP32 matmul",
            min_kernarg=FP32_MATMUL_KERNARG_SIZE,
            lds_bytes=FP32_MATMUL_LDS_BYTES,
        )
        global_threads, local_threads = fp32_matmul_launch(spec)
        dispatch, _wptr, _queue = self._submit_kernel(
            kernel,
            fp32_matmul_kernargs(kernel, spec),
            global_threads,
            wait=wait,
            timeout=timeout,
            kernel_name="FP32_MATMUL",
            sizes=(spec.batch, spec.m, spec.n, spec.k),
            local_threads=local_threads,
        )
        return dispatch

    def execute_reduce(
        self,
        kernel: "AmdKernelImage",
        spec: AmdReduceSpec,
        *,
        timeout: float = _DEFAULT_TIMEOUT_SECONDS,
        wait: bool = True,
        validated: bool = False,
    ) -> DispatchSpec:
        _validate_timeout(timeout)
        self._ensure_open()
        if not isinstance(wait, bool):
            msg = f"wait must be a bool, got {type(wait).__name__}"
            raise TypeError(msg)
        if not self.options.async_submit:
            self._wait_before_submit(timeout)
        if not validated:
            validate_reduce_spec(spec)
        self._validate_kernel(
            kernel,
            label="reduce",
            min_kernarg=AMD_REDUCE_KERNARG_SIZE,
            lds_bytes=AMD_REDUCE_LDS_BYTES,
        )
        global_threads, local_threads = reduce_launch(spec)
        dispatch, _wptr, _queue = self._submit_kernel(
            kernel,
            reduce_kernargs(kernel, spec),
            global_threads,
            wait=wait,
            timeout=timeout,
            kernel_name=spec.operation.name,
            sizes=(*spec.sizes, spec.extent),
            local_threads=local_threads,
        )
        return dispatch

    def execute_scan(
        self,
        kernel: "AmdKernelImage",
        spec: AmdScanSpec,
        *,
        timeout: float = _DEFAULT_TIMEOUT_SECONDS,
        wait: bool = True,
        validated: bool = False,
    ) -> DispatchSpec:
        _validate_timeout(timeout)
        self._ensure_open()
        if not isinstance(wait, bool):
            msg = f"wait must be a bool, got {type(wait).__name__}"
            raise TypeError(msg)
        if not self.options.async_submit:
            self._wait_before_submit(timeout)
        if not validated:
            validate_scan_spec(spec)
        self._validate_kernel(
            kernel,
            label="scan",
            min_kernarg=AMD_SCAN_KERNARG_SIZE,
            lds_bytes=AMD_SCAN_LDS_BYTES,
        )
        global_threads, local_threads = scan_launch(spec)
        dispatch, _wptr, _queue = self._submit_kernel(
            kernel,
            scan_kernargs(kernel, spec),
            global_threads,
            wait=wait,
            timeout=timeout,
            kernel_name=spec.operation.name,
            sizes=(*spec.sizes, spec.scan_extent),
            local_threads=local_threads,
        )
        return dispatch

    def execute_compact(
        self,
        kernel: "AmdKernelImage",
        spec: AmdCompactSpec,
        *,
        timeout: float = _DEFAULT_TIMEOUT_SECONDS,
        wait: bool = True,
        validated: bool = False,
    ) -> DispatchSpec:
        _validate_timeout(timeout)
        self._ensure_open()
        if not isinstance(wait, bool):
            msg = f"wait must be a bool, got {type(wait).__name__}"
            raise TypeError(msg)
        if not self.options.async_submit:
            self._wait_before_submit(timeout)
        if not validated:
            validate_compact_spec(spec)
        self._validate_kernel(
            kernel,
            label="compact",
            min_kernarg=AMD_COMPACT_KERNARG_SIZE,
            lds_bytes=0,
        )
        global_threads, local_threads = compact_launch(spec)
        dispatch, _wptr, _queue = self._submit_kernel(
            kernel,
            compact_kernargs(kernel, spec),
            global_threads,
            wait=wait,
            timeout=timeout,
            kernel_name=spec.operation.name,
            sizes=spec.sizes,
            local_threads=local_threads,
        )
        return dispatch

    def execute_sort(
        self,
        kernel: "AmdKernelImage",
        spec: AmdSortSpec,
        *,
        timeout: float = _DEFAULT_TIMEOUT_SECONDS,
        wait: bool = True,
        validated: bool = False,
    ) -> DispatchSpec:
        _validate_timeout(timeout)
        self._ensure_open()
        if not isinstance(wait, bool):
            msg = f"wait must be a bool, got {type(wait).__name__}"
            raise TypeError(msg)
        if not self.options.async_submit:
            self._wait_before_submit(timeout)
        if not validated:
            validate_sort_spec(spec)
        self._validate_kernel(
            kernel,
            label="sort",
            min_kernarg=AMD_SORT_KERNARG_SIZE,
            max_lds_bytes=AMD_SORT_LDS_BYTES,
        )
        global_threads, local_threads = sort_launch(spec)
        dispatch, _wptr, _queue = self._submit_kernel(
            kernel,
            sort_kernargs(kernel, spec),
            global_threads,
            wait=wait,
            timeout=timeout,
            kernel_name=spec.operation.name,
            sizes=(*spec.sizes, spec.sort_extent),
            local_threads=local_threads,
        )
        return dispatch

    def execute_scatter(
        self,
        kernel: "AmdKernelImage",
        spec: AmdScatterSpec,
        *,
        timeout: float = _DEFAULT_TIMEOUT_SECONDS,
        wait: bool = True,
        validated: bool = False,
    ) -> DispatchSpec:
        _validate_timeout(timeout)
        self._ensure_open()
        if not isinstance(wait, bool):
            msg = f"wait must be a bool, got {type(wait).__name__}"
            raise TypeError(msg)
        if not self.options.async_submit:
            self._wait_before_submit(timeout)
        if not validated:
            validate_scatter_spec(spec)
        self._validate_kernel(
            kernel,
            label="scatter",
            min_kernarg=AMD_SCATTER_KERNARG_SIZE,
            max_lds_bytes=AMD_SCATTER_MAX_LDS_BYTES,
        )
        global_threads, local_threads = scatter_launch(spec)
        dispatch, _wptr, _queue = self._submit_kernel(
            kernel,
            scatter_kernargs(kernel, spec),
            global_threads,
            wait=wait,
            timeout=timeout,
            kernel_name=spec.operation.name,
            sizes=spec.out_sizes,
            local_threads=local_threads,
        )
        return dispatch

    def execute_im2col(
        self,
        kernel: "AmdKernelImage",
        spec: AmdIm2ColAnySpec,
        *,
        timeout: float = _DEFAULT_TIMEOUT_SECONDS,
        wait: bool = True,
        validated: bool = False,
    ) -> DispatchSpec:
        _validate_timeout(timeout)
        self._ensure_open()
        if not isinstance(wait, bool):
            msg = f"wait must be a bool, got {type(wait).__name__}"
            raise TypeError(msg)
        if not self.options.async_submit:
            self._wait_before_submit(timeout)
        if not validated:
            validate_im2col_spec(spec)
        self._validate_kernel(
            kernel,
            label="im2col",
            min_kernarg=AMD_IM2COL_KERNARG_SIZE,
            lds_bytes=AMD_IM2COL_LDS_BYTES,
        )
        global_threads, local_threads = im2col_launch(spec)
        dispatch, _wptr, _queue = self._submit_kernel(
            kernel,
            im2col_kernargs(kernel, spec),
            global_threads,
            wait=wait,
            timeout=timeout,
            kernel_name=spec.operation.name,
            sizes=(spec.output_elements,),
            local_threads=local_threads,
        )
        return dispatch

    def execute_custom(
        self,
        spec: AmdCustomLaunchSpec,
        *,
        timeout: float = _DEFAULT_TIMEOUT_SECONDS,
        wait: bool = True,
        validated: bool = False,
    ) -> DispatchSpec:
        _validate_timeout(timeout)
        self._ensure_open()
        if not isinstance(wait, bool):
            msg = f"wait must be a bool, got {type(wait).__name__}"
            raise TypeError(msg)
        if not self.options.async_submit:
            self._wait_before_submit(timeout)
        if not validated:
            max_image_bytes = None if self._capture is not None else AMD_CUSTOM_MAX_IMAGE_BYTES
            validate_custom_launch_spec(spec, max_image_bytes=max_image_bytes)
        global_size, local_size = resolve_custom_launch_dimensions(spec)
        self._validate_kernel(
            spec.kernel,
            label=spec.kernel_name,
            min_kernarg=0,
            max_lds_bytes=AMD_CUSTOM_MAX_LDS_BYTES,
        )
        flat_global = global_size[0] * global_size[1] * global_size[2]
        flat_local = local_size[0] * local_size[1] * local_size[2]
        dispatch, _wptr, _queue = self._submit_kernel(
            spec.kernel,
            spec.kernargs,
            flat_global,
            wait=wait,
            timeout=timeout,
            kernel_name=spec.kernel_name,
            sizes=spec.sizes,
            local_threads=flat_local,
            global_size=global_size,
            local_size=local_size,
        )
        return dispatch

    def _submit_kernel(  # noqa: PLR0913
        self,
        kernel: "AmdKernelImage",
        kernargs: bytes,
        global_threads: int,
        *,
        wait: bool,
        timeout: float,
        kernel_name: str = "kernel",
        sizes: tuple[int, ...] = (),
        local_threads: int = _LOCAL_THREADS,
        global_size: tuple[int, int, int] | None = None,
        local_size: tuple[int, int, int] | None = None,
    ) -> tuple[DispatchSpec, int, _PersistentQueue]:
        resolved_global, resolved_local = _resolve_submit_dimensions(
            global_threads,
            local_threads,
            global_size=global_size,
            local_size=local_size,
        )
        flat_global = resolved_global[0] * resolved_global[1] * resolved_global[2]
        flat_local = resolved_local[0] * resolved_local[1] * resolved_local[2]
        slot_size = self._kernargs.slot_size
        if max(kernel.kernarg_segment_size, len(kernargs)) > slot_size:
            msg = (
                f"AMD kernel arguments ({kernel.kernarg_segment_size} bytes) exceed one "
                f"argument slot ({slot_size} bytes)"
            )
            raise AmdQueueStateError(msg)
        capture = self._capture
        if capture is not None:
            capture.launches.append(
                RecordedLaunch(
                    kernel,
                    kernargs,
                    flat_global,
                    current_label() or kernel_name,
                    kernel_name,
                    sizes,
                    flat_local,
                    global_size=resolved_global,
                    local_size=resolved_local,
                )
            )
            queue = self._ensure_queue()
            return (
                self._dispatch_spec(
                    kernel,
                    flat_global,
                    0,
                    self._kernargs.base_virtual,
                    flat_local,
                    global_size=resolved_global,
                    local_size=resolved_local,
                ),
                self._wptr,
                queue,
            )
        if len(kernel.image) > AMD_PERSISTENT_VECTOR_IMAGE_SLOT_SIZE:
            msg = (
                f"AMD persistent kernel image size {len(kernel.image)} exceeds slot capacity "
                f"{AMD_PERSISTENT_VECTOR_IMAGE_SLOT_SIZE}"
            )
            raise AmdQueueStateError(msg)
        image_offset = self._select_image_offset(kernel)
        if self._batching:
            self._record_launch(self._next_completion_value, kernel_name, sizes)
            return self._enqueue(
                kernel,
                kernargs,
                flat_global,
                image_offset,
                wait=wait,
                timeout=timeout,
                local_threads=flat_local,
                global_size=resolved_global,
                local_size=resolved_local,
            )
        prepared = self._prepare_dispatch(
            kernel,
            kernargs,
            flat_global,
            image_offset,
            flat_local,
            global_size=resolved_global,
            local_size=resolved_local,
        )
        self._record_launch(prepared.spec.completion_value, kernel_name, sizes)
        queue = self._ensure_queue()
        try:
            # A slot's image is immutable until the queue recycles, so upload it only once.
            if kernel not in self._resident_images:
                self._vram.write(queue.image_physical_address + prepared.image_offset, kernel.image)
                self._resident_images.add(kernel)
                self.counters.image_uploads += 1
            self._vram.write(
                queue.kernarg_physical_address + prepared.kernarg_offset,
                _padded_kernargs(kernel, prepared.kernargs),
            )
            wptr = self._submit(queue, prepared.submission)
            self._wptr = wptr
            self._sdma_gl2_dirty = False
            self._submitted_value = prepared.spec.completion_value
            self._next_completion_value += 1
            self.counters.launches += 1
            self._pending_completion = prepared.spec.completion_value
            if wait:
                self.synchronize(timeout=timeout)
        except Exception:
            self._unsafe = True
            raise
        return prepared.spec, wptr, queue

    def _ensure_queue(self) -> _PersistentQueue:
        queue = self._queue
        if queue is not None:
            return queue
        if self._owned is not None:
            msg = "AMD persistent vector queue has inconsistent owned resource state"
            raise AmdQueueStateError(msg)
        self._started = True
        queue = self._start()
        self._resident_images.clear()
        return queue

    def _ring_room(self) -> int:
        if self._wptr > 0 and self._wptr % _RING_DWORD_COUNT == 0:
            return 0
        return _RING_DWORD_COUNT - self._wptr % _RING_DWORD_COUNT

    def _enqueue(  # noqa: PLR0913
        self,
        kernel: "AmdKernelImage",
        kernargs: bytes,
        global_threads: int,
        image_offset: int,
        *,
        wait: bool,
        timeout: float,
        local_threads: int = _LOCAL_THREADS,
        global_size: tuple[int, int, int] | None = None,
        local_size: tuple[int, int, int] | None = None,
    ) -> tuple[DispatchSpec, int, _PersistentQueue]:
        if self._next_completion_value > _U32_MAX:
            msg = "AMD persistent completion counter would wrap its nonzero u32 values"
            raise AmdQueueStateError(msg)
        # Keep room for the open batch's and a new batch's ring entries, so a recycle never
        # happens with a batch open: its commands live in this queue's memory.
        if self._ring_room() < 2 * _INDIRECT_BUFFER_DWORDS:
            self._flush_batch()
            self._recycle()
            image_offset = self._select_image_offset(kernel)
        queue = self._ensure_queue()
        try:
            if kernel not in self._resident_images:
                self._vram.write(queue.image_physical_address + image_offset, kernel.image)
                self._resident_images.add(kernel)
                self.counters.image_uploads += 1
            blocking = self._kernargs.blocking_value()
            if blocking is not None and blocking > self._completed_floor:
                self._wait_for(blocking, SyncReason.KERNARG_REUSE, timeout)
            value = self._next_completion_value
            kernarg_virtual, kernarg_offset = self._kernargs.reserve(value)
            spec = self._dispatch_spec(
                kernel,
                global_threads,
                image_offset,
                kernarg_virtual,
                local_threads,
                global_size=global_size,
                local_size=local_size,
            )
            if not self._batch_count and self.options.in_stream_visibility:
                self._batch_words.extend(encode_hdp_flush_barrier(self._nbif))
                self._sdma_gl2_dirty = False
            elif self._sdma_gl2_dirty:
                self._batch_words.extend((*encode_cs_partial_flush(), *encode_full_acquire_mem()))
                self._sdma_gl2_dirty = False
            self._batch_words.extend(self._ordered_dispatch(spec))
            self._batch_kernargs.append(
                (kernarg_offset, kernargs.ljust(self._kernargs.slot_size, b"\0"))
            )
            self._batch_count += 1
            self._next_completion_value += 1
            self.counters.launches += 1
            self._pending_completion = value
            if self._batch_count >= self.options.batch_dispatches:
                self._flush_batch()
            if wait:
                self.synchronize(timeout=timeout)
        except Exception:
            self._unsafe = True
            raise
        return spec, self._wptr, queue

    def _flush_batch(self) -> None:
        if not self._batch_count:
            return
        queue = self._queue
        if queue is None:
            self._unsafe = True
            msg = "AMD persistent batch has no owning queue"
            raise AmdQueueStateError(msg)
        last_value = self._next_completion_value - 1
        nbytes = len(self._batch_words) * _DWORD_SIZE
        blocking = self._arena.blocking_value(nbytes)
        if blocking is not None and blocking > self._completed_floor:
            self._wait_for(blocking, SyncReason.ARENA_REUSE)
        arena_virtual, arena_offset = self._arena.reserve(nbytes, last_value)
        packet = encode_indirect_buffer(arena_virtual, len(self._batch_words))
        submission = write_ring(packet, ring_dwords=_RING_DWORD_COUNT, wptr=self._wptr)
        if len(submission.ring_writes) != 1:
            self._unsafe = True
            msg = "AMD persistent batch entry would split at the ring boundary"
            raise AmdQueueStateError(msg)
        try:
            for offset, data in _contiguous_runs(self._batch_kernargs):
                self._vram.write(queue.kernarg_physical_address + offset, data)
            self._vram.write(
                queue.arena_physical_address + arena_offset,
                struct.pack(f"<{len(self._batch_words)}I", *self._batch_words),
            )
            self._wptr = self._submit(queue, submission)
        except Exception:
            self._unsafe = True
            raise
        self._submitted_value = last_value
        self.counters.batches += 1
        self._batch_words = []
        self._batch_kernargs = []
        self._batch_count = 0

    def begin_capture(self, graph: StreamGraph) -> None:
        self._ensure_open()
        if self._capture is not None:
            msg = "the stream is already capturing a graph"
            raise AmdQueueStateError(msg)
        self._flush_batch()
        self._ensure_queue()
        self._capture = graph

    def abort_capture(self, graph: StreamGraph) -> None:
        if self._capture is graph:
            self._capture = None

    def end_capture(self, graph: StreamGraph, allocate: "Callable[[int], tuple[int, int]]") -> None:
        if self._capture is not graph:
            msg = "end_capture does not match the active capture"
            raise AmdQueueStateError(msg)
        self._capture = None
        self.counters.graph_captures += 1
        if not graph.launches:
            return
        barrier = encode_hdp_flush_barrier(self._nbif) if self.options.in_stream_visibility else ()
        self._check_graph_length(graph, len(barrier))
        image_offsets: dict[AmdKernelImage, int] = {}
        image_size = 0
        for launch in graph.launches:
            if launch.kernel not in image_offsets:
                image_offsets[launch.kernel] = image_size
                image_size += _align(len(launch.kernel.image), _GRAPH_IMAGE_ALIGNMENT)
        kernarg_offsets = []
        kernarg_size = _GRAPH_SCRATCH_BYTES  # the launches' completion writes land here
        for launch in graph.launches:
            kernarg_offsets.append(kernarg_size)
            width = max(len(launch.kernargs), launch.kernel.kernarg_segment_size)
            kernarg_size += _align(width, _GRAPH_KERNARG_ALIGNMENT)
        image_virtual, image_physical = allocate(image_size)
        kernarg_virtual, kernarg_physical = allocate(kernarg_size)
        words: list[int] = list(barrier)
        for index, launch in enumerate(graph.launches):
            kernel = launch.kernel
            spec = DispatchSpec(
                program_base=image_virtual + image_offsets[kernel],
                entry_point=kernel.entry_point,
                kernarg_address=kernarg_virtual + kernarg_offsets[index],
                completion_address=kernarg_virtual,
                rsrc1=kernel.rsrc1,
                rsrc2=kernel.rsrc2,
                rsrc3=kernel.rsrc3,
                global_size=launch.effective_global_size,
                local_size=launch.effective_local_size,
                wave32=kernel.wave32,
                completion_value=index + 1,
            )
            # Graph launches always wait for their predecessor, whatever the eager options.
            words.extend((*encode_cs_partial_flush(), *encode_dispatch(spec)))
        commands = struct.pack(f"<{len(words)}I", *words)
        command_virtual, command_physical = allocate(len(commands))
        images = bytearray(image_size)
        for kernel, offset in image_offsets.items():
            images[offset : offset + len(kernel.image)] = kernel.image
        kernargs = bytearray(kernarg_size)
        for offset, launch in zip(kernarg_offsets, graph.launches, strict=True):
            kernargs[offset : offset + len(launch.kernargs)] = launch.kernargs
        try:
            self._vram.write(image_physical, bytes(images))
            self._vram.write(kernarg_physical, bytes(kernargs))
            self._vram.write(command_physical, commands)
        except Exception:
            self._unsafe = True
            raise
        graph.command_words = tuple(words)
        graph.command_virtual = command_virtual
        graph.image_bytes = image_size
        graph.kernarg_bytes = kernarg_size
        graph.kernarg_virtual = kernarg_virtual
        graph.kernarg_offsets = tuple(kernarg_offsets)

    def _check_graph_length(self, graph: StreamGraph, barrier_dwords: int) -> None:
        first = graph.launches[0]
        probe = DispatchSpec(
            program_base=self._queue_end_virtual_address,
            entry_point=first.kernel.entry_point,
            kernarg_address=self._kernargs.base_virtual,
            completion_address=self._completion_virtual_address,
            rsrc1=first.kernel.rsrc1,
            rsrc2=first.kernel.rsrc2,
            rsrc3=first.kernel.rsrc3,
            global_size=first.effective_global_size,
            local_size=first.effective_local_size,
            wave32=first.kernel.wave32,
        )
        launch_dwords = len(encode_cs_partial_flush()) + len(encode_dispatch(probe))
        total_dwords = barrier_dwords + launch_dwords * len(graph.launches)
        if total_dwords > _INDIRECT_BUFFER_MAX_DWORDS:
            msg = (
                f"a graph of {len(graph.launches)} launches needs {total_dwords} command dwords; "
                f"one indirect buffer holds {_INDIRECT_BUFFER_MAX_DWORDS}"
            )
            raise ValueError(msg)

    def replay(self, graph: StreamGraph) -> None:
        self._ensure_open()
        if self._capture is not None:
            msg = "cannot replay a graph while capturing"
            raise AmdQueueStateError(msg)
        if not graph.command_words:
            return
        if self._next_completion_value > _U32_MAX:
            msg = "AMD persistent completion counter would wrap its nonzero u32 values"
            raise AmdQueueStateError(msg)
        self._flush_batch()
        alone = self._pending_completion is None
        value = self._next_completion_value
        body = encode_indirect_buffer(graph.command_virtual, graph.command_dwords)
        if self.trace is not None:
            slot = self._timestamps_virtual + (value % _TRACE_SLOTS) * _TIMESTAMP_PAIR_BYTES
            body = (*encode_gpu_timestamp(slot), *body, *encode_gpu_timestamp(slot + 8))
        packet = (
            # Drain prior waves before full ACQUIRE_MEM invalidates SQ I-cache on reused code VAs.
            *encode_cs_partial_flush(),
            *encode_full_acquire_mem(),
            *body,
            *encode_nop(
                completion_address=self._completion_virtual_address, completion_value=value
            ),
        )
        if self._ring_room() < len(packet):
            self._recycle()
        queue = self._ensure_queue()
        submission = write_ring(packet, ring_dwords=_RING_DWORD_COUNT, wptr=self._wptr)
        if len(submission.ring_writes) != 1:
            self._unsafe = True
            msg = "AMD graph replay entry would split at the ring boundary"
            raise AmdQueueStateError(msg)
        self._record_launch(value, "graph.replay", (len(graph.launches),))
        try:
            self._wptr = self._submit(queue, submission)
        except Exception:
            self._unsafe = True
            raise
        self._sdma_gl2_dirty = False
        self._submitted_value = value
        self._next_completion_value += 1
        self._pending_completion = value
        self.counters.graph_replays += 1
        self.counters.graph_launches += len(graph.launches)
        self._replay_in_flight = _ReplayInFlight(
            graph=graph, value=value, submitted_at=monotonic(), alone=alone
        )

    def _release(self, resources: _QueueResources) -> None:  # ty: ignore[missing-override-decorator]
        resources.manager.unmap_many(reversed(resources.mapped_virtual_addresses))
        for physical_address in reversed(resources.allocations):
            self._allocator.free(physical_address)

    def _recycle(self) -> None:
        self.counters.queue_recycles += 1
        self.close()
        self._closed = False
        self._started = False
        self._wptr = 0
        self._image_slots.clear()
        self._resident_images.clear()
        # close() drained the stream, so every issued token has completed.
        self._completed_floor = self._last_token()
        self._kernargs.reset()
        self._arena.reset()

    def close(self, *, timeout: float = _DEFAULT_TIMEOUT_SECONDS) -> None:
        _validate_timeout(timeout)
        if self._closed:
            return
        if self._unsafe:
            msg = (
                "AMD persistent vector queue is quarantined after a lifecycle failure; "
                "refusing unsafe teardown"
            )
            raise AmdQueueStateError(msg)
        self.synchronize(timeout=timeout)
        owned = self._owned
        if owned is None:
            self._closed = True
            return
        queue = self._queue
        if queue is None:
            self._unsafe = True
            msg = "AMD persistent vector queue has inconsistent owned resource state"
            raise AmdQueueStateError(msg)
        try:
            self._teardown(owned, timeout)
        except Exception:
            self._unsafe = True
            raise
        self._owned = None
        self._queue = None
        self._image_slots.clear()
        self._closed = True


def _resolve_1d_submit_dimensions(
    global_threads: int,
    local_threads: int,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    if local_threads not in _LOCAL_THREAD_CHOICES:
        choices = sorted(_LOCAL_THREAD_CHOICES)
        msg = f"local_threads must be one of {choices}, got {local_threads}"
        raise ValueError(msg)
    if not 0 < global_threads <= _U32_MAX:
        msg = f"global_threads must be in (0, {_U32_MAX}], got {global_threads}"
        raise ValueError(msg)
    if global_threads % local_threads:
        msg = (
            f"global_threads ({global_threads}) must be a multiple of "
            f"local_threads ({local_threads})"
        )
        raise ValueError(msg)
    return (global_threads, 1, 1), (local_threads, 1, 1)


def _resolve_3d_submit_dimensions(
    global_size: tuple[int, int, int] | None,
    local_size: tuple[int, int, int] | None,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    if global_size is None or local_size is None:
        msg = "3D dispatch requires both global_size and local_size threads"
        raise ValueError(msg)
    if len(global_size) != _DISPATCH_DIMS or len(local_size) != _DISPATCH_DIMS:
        msg = "global_size and local_size must each specify 3 thread dimensions"
        raise ValueError(msg)
    lx, ly, lz = local_size
    gx, gy, gz = global_size
    if any(not 1 <= dim <= AMD_CUSTOM_MAX_LOCAL_THREADS for dim in (lx, ly, lz)):
        msg = (
            f"local_size threads per axis must be in [1, {AMD_CUSTOM_MAX_LOCAL_THREADS}], "
            f"got {local_size}"
        )
        raise ValueError(msg)
    flat_local = lx * ly * lz
    if flat_local not in _LOCAL_THREAD_CHOICES:
        msg = f"local_size total threads ({flat_local}) must be a Wave32 multiple in [32, 1024]"
        raise ValueError(msg)
    for axis_name, g_dim, l_dim, max_grid in (
        ("X", gx, lx, AMD_CUSTOM_MAX_GRID_X),
        ("Y", gy, ly, AMD_CUSTOM_MAX_GRID_YZ),
        ("Z", gz, lz, AMD_CUSTOM_MAX_GRID_YZ),
    ):
        if not 0 < g_dim <= _U32_MAX:
            msg = f"global_size {axis_name} threads ({g_dim}) must be in (0, {_U32_MAX}]"
            raise ValueError(msg)
        if g_dim % l_dim:
            msg = (
                f"global_size {axis_name} threads ({g_dim}) must be a multiple of "
                f"local_size {axis_name} threads ({l_dim})"
            )
            raise ValueError(msg)
        if g_dim // l_dim > max_grid:
            msg = (
                f"workgroup count {g_dim // l_dim} along {axis_name} ({g_dim} threads) "
                f"exceeds RDNA4 16-bit Y/Z grid limit {max_grid}"
            )
            raise ValueError(msg)
    return (gx, gy, gz), (lx, ly, lz)


def _resolve_submit_dimensions(
    global_threads: int,
    local_threads: int,
    *,
    global_size: tuple[int, int, int] | None,
    local_size: tuple[int, int, int] | None,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    if global_size is None and local_size is None:
        return _resolve_1d_submit_dimensions(global_threads, local_threads)
    return _resolve_3d_submit_dimensions(global_size, local_size)


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) & -alignment


def _padded_kernargs(kernel: "AmdKernelImage", kernargs: bytes) -> bytes:
    target = max(_DWORD_SIZE, kernel.kernarg_segment_size, len(kernargs))
    if len(kernargs) < target or len(kernargs) % _DWORD_SIZE:
        return kernargs.ljust(_align(target, _DWORD_SIZE), b"\0")
    return kernargs


def _contiguous_runs(writes: list[tuple[int, bytes]]) -> list[tuple[int, bytes]]:
    runs: list[tuple[int, bytearray]] = []
    for offset, data in writes:
        if runs and runs[-1][0] + len(runs[-1][1]) == offset:
            runs[-1][1].extend(data)
        else:
            runs.append((offset, bytearray(data)))
    return [(offset, bytes(data)) for offset, data in runs]
