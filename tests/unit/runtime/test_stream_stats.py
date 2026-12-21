from typing import TYPE_CHECKING

import pytest
from typing_extensions import override

from chestnut_pci.usb_session import (
    ASM24_H2D_CHUNK_SIZE,
    ASM24_SRAM_DMA_BASE,
    ASM24_SRAM_SIZE,
    Asm24BulkDma,
    Asm24D2hChunk,
    Asm24H2dChunk,
    BridgeDmaScratch,
    _open_byte_view,
    plan_asm24_d2h_chunks,
    plan_asm24_h2d_chunks,
)
from chestnut_runtime import stream_stats
from chestnut_runtime.stream_stats import (
    CountingAsm24Session,
    CountingBridgeSession,
    CountingSession,
    StreamCounters,
    SyncReason,
    wrap_counting_session,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from chestnut_pci.usb_session import PciTransport, ReadableBuffer, WritableBuffer


class _PlainRecordingSession:
    def __init__(self) -> None:
        self.closed = False
        self.verified = False
        self.writes: list[tuple[int, bytes]] = []
        self.config_reads: list[tuple[int, int, int, int, int]] = []
        self.config_writes: list[tuple[int, int, int, int, int, int]] = []

    def pcie_mem_read(self, address: int, size: int) -> bytes:
        del address
        return bytes([0x5A]) * size

    def pcie_mem_read_into(self, address: int, buffer: "WritableBuffer") -> int:
        with _open_byte_view(buffer, writable=True) as view:
            payload = self.pcie_mem_read(address, len(view))
            view[:] = payload
            return len(payload)

    def pcie_mem_write(self, address: int, data: "ReadableBuffer") -> None:
        with _open_byte_view(data, writable=False) as view:
            self.writes.append((address, bytes(view)))

    def pci_config_read(
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        size: int = 4,
    ) -> int:
        self.config_reads.append((bus, device, function, offset, size))
        return 0x1002

    def pci_config_write(  # noqa: PLR0913, PLR0917
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        value: int,
        size: int = 4,
    ) -> None:
        self.config_writes.append((bus, device, function, offset, value, size))

    def verify_link(self) -> None:
        self.verified = True

    def close(self) -> None:
        self.closed = True


class _BridgeRecordingSession(_PlainRecordingSession):
    def __init__(self) -> None:
        super().__init__()
        self.sram_writes: list[tuple[bytes, int]] = []
        self.sram_reads: list[tuple[int, int]] = []

    @property
    def sram_dma_base(self) -> int:
        return ASM24_SRAM_DMA_BASE

    @property
    def sram_size(self) -> int:
        return ASM24_SRAM_SIZE

    def sram_write(self, data: "ReadableBuffer", *, slot_start: int = 0) -> None:
        with _open_byte_view(data, writable=False) as view:
            self.sram_writes.append((bytes(view), slot_start))

    def sram_read(self, size: int, *, slot_start: int = 0) -> bytes:
        self.sram_reads.append((size, slot_start))
        return b"\xab" * size


class _Asm24RecordingSession(_BridgeRecordingSession):
    def __init__(self) -> None:
        super().__init__()
        self.xdata = bytearray(0x10000)
        self.stream_writes: list[tuple[bytes, tuple[Asm24H2dChunk, ...], int]] = []
        self.stream_reads: list[tuple[int, tuple[Asm24D2hChunk, ...], int]] = []

    def xdata_read(self, address: int, size: int) -> bytes:
        return bytes(self.xdata[address : address + size])

    def xdata_write(self, address: int, data: "ReadableBuffer") -> None:
        with _open_byte_view(data, writable=False) as view:
            self.xdata[address : address + view.nbytes] = view

    def pcie_poke_u32(self, address: int, value: int) -> None:
        self.writes.append((address, value.to_bytes(4, "little")))

    def sram_stream_write(
        self,
        data: "ReadableBuffer",
        chunks: "Sequence[Asm24H2dChunk]",
        *,
        on_armed: "Callable[[], None]",
        timeout_ms: int = 10000,
    ) -> None:
        with _open_byte_view(data, writable=False) as view:
            payload = bytes(view)
        if chunks:
            on_armed()
        self.stream_writes.append((payload, tuple(chunks), timeout_ms))

    def sram_stream_read_into(
        self,
        buffer: "WritableBuffer",
        chunks: "Sequence[Asm24D2hChunk]",
        *,
        on_armed: "Callable[[], None]",
        release_chunk: "Callable[[int], None]",
        timeout_ms: int = 30000,
    ) -> int:
        with _open_byte_view(buffer, writable=True) as view:
            if chunks:
                on_armed()
                for chunk in chunks:
                    release_chunk(chunk.index + 1)
            view[:] = bytes([0xCD]) * view.nbytes
            self.stream_reads.append((view.nbytes, tuple(chunks), timeout_ms))
            return view.nbytes


class _Clock:
    """Stands in for the counters' clock: only a transfer on a slow session moves it on."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class _SlowSession(_Asm24RecordingSession):
    """A memory transfer takes `transfer_seconds`; a stream takes that on each side of arming."""

    def __init__(self, clock: _Clock, transfer_seconds: float) -> None:
        super().__init__()
        self._clock = clock
        self._transfer_seconds = transfer_seconds

    def _take_time(self) -> None:
        self._clock.now += self._transfer_seconds

    @override
    def pcie_mem_read(self, address: int, size: int) -> bytes:
        self._take_time()
        return super().pcie_mem_read(address, size)

    @override
    def pcie_mem_write(self, address: int, data: "ReadableBuffer") -> None:
        self._take_time()
        super().pcie_mem_write(address, data)

    @override
    def pcie_poke_u32(self, address: int, value: int) -> None:
        self._take_time()
        super().pcie_poke_u32(address, value)

    @override
    def sram_stream_write(
        self,
        data: "ReadableBuffer",
        chunks: "Sequence[Asm24H2dChunk]",
        *,
        on_armed: "Callable[[], None]",
        timeout_ms: int = 10000,
    ) -> None:
        self._take_time()
        super().sram_stream_write(data, chunks, on_armed=on_armed, timeout_ms=timeout_ms)
        self._take_time()

    @override
    def sram_stream_read_into(
        self,
        buffer: "WritableBuffer",
        chunks: "Sequence[Asm24D2hChunk]",
        *,
        on_armed: "Callable[[], None]",
        release_chunk: "Callable[[int], None]",
        timeout_ms: int = 30000,
    ) -> int:
        self._take_time()
        count = super().sram_stream_read_into(
            buffer, chunks, on_armed=on_armed, release_chunk=release_chunk, timeout_ms=timeout_ms
        )
        self._take_time()
        return count


def _slow_session(
    monkeypatch: pytest.MonkeyPatch, transfer_seconds: float
) -> tuple["PciTransport", StreamCounters, _Clock]:
    clock = _Clock()
    monkeypatch.setattr(stream_stats, "perf_counter", clock)
    counters = StreamCounters()
    return wrap_counting_session(_SlowSession(clock, transfer_seconds), counters), counters, clock


def test_usb_seconds_are_the_time_spent_inside_counted_reads_and_writes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, counters, clock = _slow_session(monkeypatch, transfer_seconds=0.25)

    session.pcie_mem_read(0x2000, 4)
    clock.now += 100.0  # The host doing something else between transfers is not USB time.
    session.pcie_mem_read_into(0x2000, bytearray(4))
    session.pcie_mem_read(0x2000, 4)
    session.pcie_mem_write(0x1000, bytes(4))
    assert isinstance(session, CountingAsm24Session)
    session.pcie_poke_u32(0x1000, 7)

    assert (counters.usb_reads, counters.usb_read_seconds) == (3, 0.75)
    assert (counters.usb_writes, counters.usb_write_seconds) == (2, 0.5)


def test_a_stream_is_not_charged_for_the_transfers_its_callbacks_make(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, counters, _ = _slow_session(monkeypatch, transfer_seconds=0.25)
    assert isinstance(session, CountingAsm24Session)
    size = ASM24_H2D_CHUNK_SIZE

    def _ring_doorbell() -> None:
        session.pcie_mem_write(0x1000_0800, bytes(8))

    def _check_then_ring_doorbell() -> None:
        session.pcie_mem_read(0x2000, 4)
        _ring_doorbell()

    session.sram_stream_write(bytes(size), plan_asm24_h2d_chunks(size), on_armed=_ring_doorbell)
    # 0.25 s to arm, 0.25 s for the doorbell write, 0.25 s to finish: 0.75 s, not 1.0 s.
    assert (counters.usb_read_seconds, counters.usb_write_seconds) == (0.0, 0.75)

    session.sram_stream_read_into(
        bytearray(size),
        plan_asm24_d2h_chunks(size),
        on_armed=_ring_doorbell,
        release_chunk=lambda seq: session.pcie_poke_u32(0x2000_0020, seq),
    )
    # Reading: arm and finish. Writing: the doorbell and the one chunk released.
    assert (counters.usb_read_seconds, counters.usb_write_seconds) == (0.5, 1.25)

    session.sram_stream_write(
        bytes(size), plan_asm24_h2d_chunks(size), on_armed=_check_then_ring_doorbell
    )
    # Writing: arm, doorbell, finish. Reading: the one check from the callback.
    assert (counters.usb_read_seconds, counters.usb_write_seconds) == (0.75, 2.0)


def test_usb_seconds_are_not_counted_for_transfers_that_are_not_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, counters, _ = _slow_session(monkeypatch, transfer_seconds=0.25)
    assert isinstance(session, CountingAsm24Session)

    # An empty stream sends nothing, so it is neither a transfer nor USB time.
    session.sram_stream_write(b"", (), on_armed=lambda: None)
    session.sram_stream_read_into(
        bytearray(), (), on_armed=lambda: None, release_chunk=lambda _: None
    )

    assert (counters.usb_reads, counters.usb_writes) == (0, 0)
    assert (counters.usb_read_seconds, counters.usb_write_seconds) == (0.0, 0.0)


def test_usb_seconds_survive_snapshot_diff_and_reset() -> None:
    counters = StreamCounters()
    counters.usb_read_seconds = 0.5
    counters.usb_write_seconds = 1.0
    before = counters.snapshot()
    counters.usb_read_seconds += 0.25
    counters.usb_write_seconds += 0.5

    delta = counters.diff(before)
    assert (delta.usb_read_seconds, delta.usb_write_seconds) == (0.25, 0.5)
    counters.reset()
    assert counters == StreamCounters()
    assert isinstance(counters.usb_read_seconds, float)
    assert isinstance(counters.usb_write_seconds, float)


def test_counting_session_counts_reads_writes_read_into_and_typed_view_bytes() -> None:
    counters = StreamCounters()
    inner = _PlainRecordingSession()
    session = CountingSession(inner, counters)

    session.pcie_mem_write(0x1000, bytes(4))
    session.pcie_mem_write(0x1004, bytes(8))
    # Typed uint32 memoryview has len(u32_view) == 4, but nbytes == 16.
    backing = bytearray(range(16))
    raw_mv = memoryview(backing)
    u32_mv = raw_mv.cast("I")
    try:
        assert len(u32_mv) == 4
        session.pcie_mem_write(0x100C, u32_mv)
    finally:
        u32_mv.release()
        raw_mv.release()

    assert session.pcie_mem_read(0x2000, 8) == b"\x5a" * 8
    dest = bytearray(12)
    assert session.pcie_mem_read_into(0x2008, dest) == 12
    assert bytes(dest) == b"\x5a" * 12

    assert (
        counters.usb_writes,
        counters.usb_bytes_written,
        counters.usb_reads,
        counters.usb_bytes_read,
    ) == (3, 28, 2, 20)
    assert inner.writes[1] == (0x1004, bytes(8))
    assert inner.writes[2] == (0x100C, bytes(range(16)))


def test_counting_bridge_session_and_wrap_counting_session() -> None:
    plain_inner = _PlainRecordingSession()
    plain_wrapped = wrap_counting_session(plain_inner, StreamCounters())
    assert isinstance(plain_wrapped, CountingSession)
    assert not isinstance(plain_wrapped, CountingBridgeSession)
    assert not isinstance(plain_wrapped, BridgeDmaScratch)
    with pytest.raises(TypeError, match="BridgeDmaScratch"):
        CountingBridgeSession(plain_inner, StreamCounters())

    bridge_inner = _BridgeRecordingSession()
    wrapped = wrap_counting_session(bridge_inner, StreamCounters())
    assert isinstance(wrapped, CountingBridgeSession)
    assert not isinstance(wrapped, CountingAsm24Session)
    assert isinstance(wrapped, BridgeDmaScratch)
    assert not isinstance(wrapped, Asm24BulkDma)
    with pytest.raises(TypeError, match="Asm24BulkDma"):
        CountingAsm24Session(bridge_inner, StreamCounters())
    assert wrapped.sram_dma_base == ASM24_SRAM_DMA_BASE
    assert wrapped.sram_size == ASM24_SRAM_SIZE

    wrapped.verify_link()
    assert wrapped.pci_config_read(4, 0, 0, 0, 2) == 0x1002
    wrapped.pci_config_write(4, 0, 0, 4, 7, 1)
    wrapped.sram_write(bytearray(b"abcd"), slot_start=2)
    assert wrapped.sram_read(3, slot_start=1) == b"\xab\xab\xab"
    wrapped.close()

    assert bridge_inner.verified
    assert bridge_inner.config_reads == [(4, 0, 0, 0, 2)]
    assert bridge_inner.config_writes == [(4, 0, 0, 4, 7, 1)]
    assert bridge_inner.sram_writes == [(b"abcd", 2)]
    assert bridge_inner.sram_reads == [(3, 1)]
    assert bridge_inner.closed


def test_diff_subtracts_snapshots() -> None:
    counters = StreamCounters()
    counters.launches = 3
    counters.usb_bytes_read = 64
    counters.record_sync(SyncReason.HOST_READ, 0.5)
    before = counters.snapshot()
    counters.launches += 2
    counters.usb_bytes_read += 32
    counters.record_sync(SyncReason.HOST_READ, 0.25)
    counters.record_sync(SyncReason.EVENT, 0.125)

    delta = counters.snapshot().diff(before)

    assert (delta.launches, before.launches) == (2, 3)
    assert delta.usb_bytes_read == 32
    assert delta.sync_waits == {SyncReason.HOST_READ: 1, SyncReason.EVENT: 1}
    assert delta.sync_seconds == {SyncReason.HOST_READ: 0.25, SyncReason.EVENT: 0.125}


def test_reset_clears_every_counter() -> None:
    counters = StreamCounters()
    counters.usb_writes = 7
    counters.usb_bytes_read = 128
    counters.record_sync(SyncReason.EXPLICIT, 1.0)
    counters.reset()
    assert counters == StreamCounters()


def test_counting_asm24_session_counts_chunks_bytes_and_callback_bar_writes() -> None:
    counters = StreamCounters()
    asm24_inner = _Asm24RecordingSession()
    wrapped = wrap_counting_session(asm24_inner, counters)
    assert isinstance(wrapped, CountingAsm24Session)
    assert isinstance(wrapped, BridgeDmaScratch)
    assert isinstance(wrapped, Asm24BulkDma)

    wrapped.xdata_write(0xA800, b"\x12\x34")
    assert wrapped.xdata_read(0xA800, 2) == b"\x12\x34"
    assert (counters.usb_writes, counters.usb_reads) == (0, 0)

    h2d_size = ASM24_H2D_CHUNK_SIZE + 16
    backing = bytearray(h2d_size)
    u32_view = memoryview(backing).cast("I")
    h2d_chunks = plan_asm24_h2d_chunks(h2d_size)
    assert len(h2d_chunks) == 2

    def _on_h2d_armed() -> None:
        # Doorbell / wptr_poll BAR writes on the wrapped session count independently.
        wrapped.pcie_mem_write(0x1000_0800, b"\x00" * 8)

    wrapped.sram_stream_write(u32_view, h2d_chunks, on_armed=_on_h2d_armed, timeout_ms=4000)
    u32_view.release()
    # 2 H2D chunks + 1 doorbell BAR write = 3 writes; h2d_size + 8 bytes written.
    assert counters.usb_writes == 3
    assert counters.usb_bytes_written == h2d_size + 8
    assert asm24_inner.stream_writes[0][2] == 4000

    d2h_size = 2 * ASM24_H2D_CHUNK_SIZE + 32
    d2h_buf = bytearray(d2h_size)
    d2h_chunks = plan_asm24_d2h_chunks(d2h_size)
    assert len(d2h_chunks) == 2

    def _on_d2h_armed() -> None:
        wrapped.pcie_mem_write(0x1000_0800, b"\x00" * 8)

    def _release_d2h_chunk(seq: int) -> None:
        wrapped.pcie_poke_u32(0x2000_0020, seq)

    n = wrapped.sram_stream_read_into(
        d2h_buf,
        d2h_chunks,
        on_armed=_on_d2h_armed,
        release_chunk=_release_d2h_chunk,
        timeout_ms=15000,
    )
    assert n == d2h_size
    assert bytes(d2h_buf) == b"\xcd" * d2h_size
    assert counters.usb_reads == 2
    assert counters.usb_bytes_read == d2h_size
    # Previous 3 writes + 1 doorbell (8 B) + 2 usb_go pokes (2 * 4 B) = 6 writes.
    assert counters.usb_writes == 6
    assert counters.usb_bytes_written == h2d_size + 8 + 8 + 8
    assert asm24_inner.stream_reads[0][2] == 15000
