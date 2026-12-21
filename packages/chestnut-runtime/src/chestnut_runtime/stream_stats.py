from dataclasses import dataclass, field, fields, replace
from enum import StrEnum
from time import perf_counter
from typing import TYPE_CHECKING

from chestnut_pci.usb_session import (
    Asm24BulkDma,
    Asm24D2hChunk,
    Asm24H2dChunk,
    BridgeDmaScratch,
    _open_byte_view,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from chestnut_pci.usb_session import PciTransport, ReadableBuffer, WritableBuffer


class SyncReason(StrEnum):
    HOST_READ = "host_read"
    HOST_WRITE = "host_write"
    EVENT = "event"
    MAPPING_CHANGE = "mapping_change"
    RNG = "rng"
    RECYCLE = "recycle"
    EXPLICIT = "explicit"
    KERNARG_REUSE = "kernarg_reuse"
    ARENA_REUSE = "arena_reuse"
    CLOSE = "close"
    SUBMIT = "submit"
    ALLOCATE = "allocate"
    FREE = "free"


@dataclass(slots=True)
class StreamCounters:
    usb_reads: int = 0
    usb_bytes_read: int = 0
    usb_writes: int = 0
    usb_bytes_written: int = 0
    # Wall time inside the reads and the writes counted above. Over a stretch of small
    # transfers, seconds divided by count is the latency of one, which is what goes up when
    # the host or the link slows down.
    usb_read_seconds: float = 0.0
    usb_write_seconds: float = 0.0
    launches: int = 0
    batches: int = 0
    host_flushes: int = 0
    tlb_flushes: int = 0
    queue_recycles: int = 0
    image_uploads: int = 0
    alloc_cache_hits: int = 0
    alloc_cache_misses: int = 0
    verify_skipped: int = 0
    verify_checked: int = 0
    graph_captures: int = 0
    graph_replays: int = 0
    graph_launches: int = 0
    completion_polls: int = 0
    sync_waits: dict[SyncReason, int] = field(default_factory=dict)
    sync_seconds: dict[SyncReason, float] = field(default_factory=dict)

    def record_sync(self, reason: SyncReason, seconds: float) -> None:
        self.sync_waits[reason] = self.sync_waits.get(reason, 0) + 1
        self.sync_seconds[reason] = self.sync_seconds.get(reason, 0.0) + seconds

    def snapshot(self) -> "StreamCounters":
        return replace(self, sync_waits=dict(self.sync_waits), sync_seconds=dict(self.sync_seconds))

    def reset(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, dict):
                value.clear()
            else:
                setattr(self, item.name, item.default)

    def diff(self, before: "StreamCounters") -> "StreamCounters":
        delta = StreamCounters()
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, dict):
                earlier = getattr(before, item.name)
                changed = {
                    key: count - earlier.get(key, 0)
                    for key, count in value.items()
                    if count != earlier.get(key, 0)
                }
                setattr(delta, item.name, changed)
            else:
                setattr(delta, item.name, value - getattr(before, item.name))
        return delta


class CountingSession:
    def __init__(self, session: "PciTransport", counters: StreamCounters) -> None:
        self._session = session
        self._counters = counters

    def pcie_mem_read(self, address: int, size: int) -> bytes:
        self._counters.usb_reads += 1
        started = perf_counter()
        data = self._session.pcie_mem_read(address, size)
        self._counters.usb_read_seconds += perf_counter() - started
        self._counters.usb_bytes_read += len(data)
        return data

    def pcie_mem_read_into(self, address: int, buffer: "WritableBuffer") -> int:
        with _open_byte_view(buffer, writable=True):
            pass
        self._counters.usb_reads += 1
        started = perf_counter()
        count = self._session.pcie_mem_read_into(address, buffer)
        self._counters.usb_read_seconds += perf_counter() - started
        self._counters.usb_bytes_read += count
        return count

    def pcie_mem_write(self, address: int, data: "ReadableBuffer") -> None:
        with _open_byte_view(data, writable=False) as view:
            nbytes = view.nbytes
        self._counters.usb_writes += 1
        self._counters.usb_bytes_written += nbytes
        started = perf_counter()
        self._session.pcie_mem_write(address, data)
        self._counters.usb_write_seconds += perf_counter() - started

    def pci_config_read(
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        size: int = 4,
    ) -> int:
        return self._session.pci_config_read(bus, device, function, offset, size)

    def pci_config_write(  # noqa: PLR0913, PLR0917
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        value: int,
        size: int = 4,
    ) -> None:
        self._session.pci_config_write(bus, device, function, offset, value, size)

    def verify_link(self) -> None:
        self._session.verify_link()

    def close(self) -> None:
        self._session.close()


class CountingBridgeSession(CountingSession):
    _bridge: BridgeDmaScratch

    def __init__(self, session: "PciTransport", counters: StreamCounters) -> None:
        if not isinstance(session, BridgeDmaScratch):
            msg = "CountingBridgeSession requires a BridgeDmaScratch transport"
            raise TypeError(msg)
        super().__init__(session, counters)
        self._bridge = session

    @property
    def sram_dma_base(self) -> int:
        return self._bridge.sram_dma_base

    @property
    def sram_size(self) -> int:
        return self._bridge.sram_size

    def sram_write(self, data: "ReadableBuffer", *, slot_start: int = 0) -> None:
        self._bridge.sram_write(data, slot_start=slot_start)

    def sram_read(self, size: int, *, slot_start: int = 0) -> bytes:
        return self._bridge.sram_read(size, slot_start=slot_start)


class CountingAsm24Session(CountingBridgeSession):
    _asm24: Asm24BulkDma

    def __init__(self, session: "PciTransport", counters: StreamCounters) -> None:
        if not isinstance(session, Asm24BulkDma):
            msg = "CountingAsm24Session requires an Asm24BulkDma transport"
            raise TypeError(msg)
        super().__init__(session, counters)
        self._asm24 = session

    def pcie_poke_u32(self, address: int, value: int) -> None:
        self._counters.usb_writes += 1
        self._counters.usb_bytes_written += 4
        started = perf_counter()
        self._asm24.pcie_poke_u32(address, value)
        self._counters.usb_write_seconds += perf_counter() - started

    def xdata_read(self, address: int, size: int) -> bytes:
        return self._asm24.xdata_read(address, size)

    def xdata_write(self, address: int, data: "ReadableBuffer") -> None:
        self._asm24.xdata_write(address, data)

    def sram_stream_write(
        self,
        data: "ReadableBuffer",
        chunks: "Sequence[Asm24H2dChunk]",
        *,
        on_armed: "Callable[[], None]",
        timeout_ms: int = 10000,
    ) -> None:
        with _open_byte_view(data, writable=False) as view:
            nbytes = view.nbytes
        if chunks:
            self._counters.usb_writes += len(chunks)
            self._counters.usb_bytes_written += nbytes
        counters = self._counters
        reads, writes = counters.usb_read_seconds, counters.usb_write_seconds
        started = perf_counter()
        self._asm24.sram_stream_write(
            data,
            chunks,
            on_armed=on_armed,
            timeout_ms=timeout_ms,
        )
        if chunks:
            # The callbacks make counted transfers of their own while the stream runs. Their
            # writes are inside the elapsed time, so the total starts again from before the
            # stream; their reads are counted as reads and taken off.
            elapsed = perf_counter() - started
            counters.usb_write_seconds = writes + elapsed - (counters.usb_read_seconds - reads)

    def sram_stream_read_into(
        self,
        buffer: "WritableBuffer",
        chunks: "Sequence[Asm24D2hChunk]",
        *,
        on_armed: "Callable[[], None]",
        release_chunk: "Callable[[int], None]",
        timeout_ms: int = 30000,
    ) -> int:
        with _open_byte_view(buffer, writable=True):
            pass
        if chunks:
            self._counters.usb_reads += len(chunks)
        counters = self._counters
        reads, writes = counters.usb_read_seconds, counters.usb_write_seconds
        started = perf_counter()
        count = self._asm24.sram_stream_read_into(
            buffer,
            chunks,
            on_armed=on_armed,
            release_chunk=release_chunk,
            timeout_ms=timeout_ms,
        )
        if chunks:
            # As in sram_stream_write, with reads and writes the other way round.
            elapsed = perf_counter() - started
            counters.usb_read_seconds = reads + elapsed - (counters.usb_write_seconds - writes)
            counters.usb_bytes_read += count
        return count


def wrap_counting_session(session: "PciTransport", counters: StreamCounters) -> "PciTransport":
    if isinstance(session, Asm24BulkDma):
        return CountingAsm24Session(session, counters)
    if isinstance(session, BridgeDmaScratch):
        return CountingBridgeSession(session, counters)
    return CountingSession(session, counters)
