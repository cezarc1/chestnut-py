import mmap
import time
from dataclasses import replace
from typing import TYPE_CHECKING, cast

from chestnut_runtime import MemoryContext, StreamOptions

if TYPE_CHECKING:
    from pathlib import Path

    from chestnut_runtime import ReadableBuffer


def test_allocate_write_read_free() -> None:
    payload = bytes(index % 251 for index in range(5000))
    with MemoryContext.open() as context:
        va = context.allocate(len(payload))
        try:
            context.write_va(va, payload)
            assert context.read_va(va, len(payload)) == payload
        finally:
            if not context._poisoned:
                context.free(va)


def test_bulk_page_table_counters_and_zero_copy_unaligned_large_mmap_transfer(
    tmp_path: "Path",
) -> None:
    total_size = (1 << 20) + 4096
    payload_len = (1 << 20) + 1031
    unaligned_offset = 3
    sentinel_byte = b"\xaa"
    expected = bytes((i * 131 + 17) & 0xFF for i in range(payload_len))
    payload_file = tmp_path / "ro_payload.bin"
    payload_file.write_bytes(expected)

    pio_options = replace(StreamOptions.from_environment(), sdma_transfers=False)
    with MemoryContext.open(stream_options=pio_options) as context:
        c0 = context.stream_counters()
        va_small = context.allocate(4096)
        c1 = context.stream_counters()
        try:
            assert c1.usb_reads - c0.usb_reads == 1
            assert c1.usb_writes - c0.usb_writes == 7
            assert c1.usb_bytes_written - c0.usb_bytes_written == 12_320

            va_large = context.allocate(total_size)
            c2 = context.stream_counters()
            try:
                assert c2.usb_reads - c1.usb_reads == 0
                assert c2.usb_writes - c1.usb_writes == 1
                assert c2.usb_bytes_written - c1.usb_bytes_written == 257 * 8

                context.write_va(va_large, sentinel_byte * total_size)

                with payload_file.open("rb") as f:
                    ro_map = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                    try:
                        w0 = context.stream_counters()
                        context.write_va(
                            va_large + unaligned_offset,
                            cast("ReadableBuffer", cast("object", ro_map)),
                        )
                        w1 = context.stream_counters()
                    finally:
                        ro_map.close()

                assert w1.usb_reads - w0.usb_reads == 2
                assert w1.usb_bytes_read - w0.usb_bytes_read == 8

                dest = bytearray(total_size)
                nread = context.read_va_into(va_large, dest)
                assert nread == total_size
                assert dest[:unaligned_offset] == sentinel_byte * unaligned_offset
                assert dest[unaligned_offset : unaligned_offset + len(expected)] == expected
                tail_start = unaligned_offset + len(expected)
                assert dest[tail_start:] == sentinel_byte * (total_size - tail_start)
            finally:
                if not context._poisoned:
                    context.free(va_large)
        finally:
            if not context._poisoned:
                context.free(va_small)


def test_usb_seconds_are_the_time_transfers_take() -> None:
    reads = 200
    with MemoryContext.open() as context:
        va = context.allocate(4096)
        try:
            before = context.stream_counters()
            started = time.perf_counter()
            context.write_va(va, bytes(4096))
            write_wall = time.perf_counter() - started
            wrote = context.stream_counters().diff(before)

            before = context.stream_counters()
            started = time.perf_counter()
            for _ in range(reads):
                assert context.read_va(va, 4) == bytes(4)
            read_wall = time.perf_counter() - started
            read = context.stream_counters().diff(before)
        finally:
            if not context._poisoned:
                context.free(va)

    assert wrote.usb_writes > 0
    assert 0 < wrote.usb_write_seconds + wrote.usb_read_seconds < write_wall
    assert (read.usb_reads, read.usb_writes, read.usb_write_seconds) == (reads, 0, 0.0)
    # The reads happen inside the loop, and the loop does little else.
    assert 0.5 * read_wall < read.usb_read_seconds < read_wall
    # A small read is a round trip to the dock: never a few microseconds, never milliseconds.
    assert 20e-6 < read.usb_read_seconds / reads < 2e-3
    print(  # noqa: T201 - the measurement is this test's output
        f"{reads} small reads in {read.usb_read_seconds * 1e3:.1f} ms of "
        f"{read_wall * 1e3:.1f} ms: {read.usb_read_seconds / reads * 1e6:.0f} us each; "
        f"a 4 KiB write: {wrote.usb_writes} writes in {wrote.usb_write_seconds * 1e3:.2f} ms"
    )


def test_sdma_zero_copy_unaligned_large_mmap_transfer(tmp_path: "Path") -> None:
    total_size = (1 << 20) + 4096
    payload_len = (1 << 20) + 1031
    unaligned_offset = 3
    sentinel_byte = b"\xaa"
    expected = bytes((i * 131 + 17) & 0xFF for i in range(payload_len))
    payload_file = tmp_path / "ro_sdma_payload.bin"
    payload_file.write_bytes(expected)

    sdma_options = replace(StreamOptions.from_environment(), sdma_transfers=True)
    with MemoryContext.open(stream_options=sdma_options) as context:
        va_large = context.allocate(total_size)
        try:
            context.write_va(va_large, sentinel_byte * total_size)
            with payload_file.open("rb") as f:
                ro_map = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                try:
                    context.write_va(
                        va_large + unaligned_offset,
                        cast("ReadableBuffer", cast("object", ro_map)),
                    )
                finally:
                    ro_map.close()
            dest = bytearray(total_size)
            assert context.read_va_into(va_large, dest) == total_size
            assert dest[:unaligned_offset] == sentinel_byte * unaligned_offset
            assert dest[unaligned_offset : unaligned_offset + len(expected)] == expected
            tail_start = unaligned_offset + len(expected)
            assert dest[tail_start:] == sentinel_byte * (total_size - tail_start)
        finally:
            if not context._poisoned:
                context.free(va_large)
