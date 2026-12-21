from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from typing_extensions import override

from chestnut_pci import (
    BarMemory,
    MmioBoundsError,
    MmioRegion,
    PciBarInfo,
    PciMemoryError,
)
from tests.unit.runtime import StubPciTransport

if TYPE_CHECKING:
    from chestnut_pci import ReadableBuffer, WritableBuffer

_BAR_SIZE = 256
_BAR = PciBarInfo(index=0, base=0x8_0000_0000, size=_BAR_SIZE, prefetch=True, is_64bit=True)
_KIND_TYPED_U32 = 3


class _StrictTlpTransport(StubPciTransport):
    def __init__(self, size: int = _BAR_SIZE, *, fill: int = 0xA5) -> None:
        self.backing = bytearray([fill]) * size
        self.tlp_reads = 0
        self.tlp_writes = 0
        self.tlp_bytes_read = 0
        self.tlp_bytes_written = 0
        self.fail_next = False

    def reset_counters(self) -> None:
        self.tlp_reads = 0
        self.tlp_writes = 0
        self.tlp_bytes_read = 0
        self.tlp_bytes_written = 0

    def _check_aligned(self, address: int, size: int) -> int:
        if (address & 0x3) != 0 or (size & 0x3) != 0:
            msg = f"Unaligned TLP address=0x{address:X}, size={size}"
            raise PciMemoryError(msg)
        offset = address - _BAR.base
        if offset < 0 or size < 0 or offset + size > len(self.backing):
            msg = f"Out-of-range TLP offset={offset}, size={size}"
            raise PciMemoryError(msg)
        if self.fail_next:
            self.fail_next = False
            msg = "Injected TLP failure"
            raise PciMemoryError(msg)
        return offset

    @override
    def pcie_mem_read(self, address: int, size: int) -> bytes:
        offset = self._check_aligned(address, size)
        self.tlp_reads += 1
        self.tlp_bytes_read += size
        return bytes(self.backing[offset : offset + size])

    @override
    def pcie_mem_read_into(self, address: int, buffer: "WritableBuffer") -> int:
        mv = memoryview(buffer)
        try:
            byte_mv = mv if (mv.ndim == 1 and mv.format == "B") else mv.cast("B")
            try:
                size = len(byte_mv)
                offset = self._check_aligned(address, size)
                self.tlp_reads += 1
                self.tlp_bytes_read += size
                byte_mv[:] = self.backing[offset : offset + size]
                return size
            finally:
                if byte_mv is not mv:
                    byte_mv.release()
        finally:
            mv.release()

    @override
    def pcie_mem_write(self, address: int, data: "ReadableBuffer") -> None:
        raw = self._to_bytes(data)
        size = len(raw)
        offset = self._check_aligned(address, size)
        self.tlp_writes += 1
        self.tlp_bytes_written += size
        self.backing[offset : offset + size] = raw


@dataclass(slots=True)
class _BarHarness:
    bar_mem: BarMemory
    transport: _StrictTlpTransport
    ref: bytearray


def _wrap_source_buffer(
    payload: bytes,
    kind: int,
) -> "tuple[ReadableBuffer, list[memoryview]]":
    to_release: list[memoryview] = []
    if kind == 0:
        return payload, to_release
    if kind == 1:
        return bytearray(payload), to_release
    if kind == 2:
        padded = bytearray(b"\xee\xff") + bytearray(payload) + bytearray(b"\xcc\xdd")
        base_mv = memoryview(padded)
        sub_mv = base_mv[2 : 2 + len(payload)]
        to_release.extend((sub_mv, base_mv))
        return sub_mv, to_release
    if len(payload) > 0 and (len(payload) % 4) == 0:
        arr = bytearray(payload)
        base_mv = memoryview(arr)
        u32_mv = base_mv.cast("I")
        to_release.extend((u32_mv, base_mv))
        return u32_mv, to_release
    padded_ro = b"\xaa" + payload + b"\xbb"
    ro_mv = memoryview(padded_ro)
    sub_ro = ro_mv[1 : 1 + len(payload)]
    to_release.extend((sub_ro, ro_mv))
    return sub_ro, to_release


def _verify_write_step(h: _BarHarness, offset: int, payload: bytes, buf_kind: int) -> None:
    length = len(payload)
    src, views = _wrap_source_buffer(payload, buf_kind)
    try:
        h.bar_mem.write(offset, src)
    finally:
        for v in views:
            v.release()
    h.ref[offset : offset + length] = payload
    assert h.transport.backing == h.ref

    if length == 0:
        assert (h.transport.tlp_reads, h.transport.tlp_writes) == (0, 0)
        assert (h.transport.tlp_bytes_read, h.transport.tlp_bytes_written) == (0, 0)
        return
    assert h.transport.tlp_bytes_read in (0, 4, 8)
    assert h.transport.tlp_bytes_written <= length + 6
    if (offset & ~3) == ((offset + length - 1) & ~3):
        expected_reads = 0 if ((offset & 3) == 0 and length == 4) else 1
        assert h.transport.tlp_reads == expected_reads
        assert h.transport.tlp_writes == 1


def _verify_read_step(h: _BarHarness, offset: int, buf_kind: int) -> None:
    length = (buf_kind * 7) % (_BAR_SIZE - offset + 1)
    result = h.bar_mem.read(offset, length)
    assert result == bytes(h.ref[offset : offset + length])
    assert (h.transport.tlp_writes, h.transport.tlp_bytes_written) == (0, 0)
    if length == 0:
        assert h.transport.tlp_reads == 0
        return
    assert h.transport.tlp_bytes_read <= length + 6
    if (offset & ~3) == ((offset + length - 1) & ~3):
        assert h.transport.tlp_reads == 1
        assert h.transport.tlp_bytes_read == 4


def _verify_read_into_step(h: _BarHarness, offset: int, buf_kind: int) -> None:
    length = (buf_kind * 11 + (offset & 7)) % (_BAR_SIZE - offset + 1)
    guard = bytearray([0xCC]) * (length + 8)
    base_mv = memoryview(guard)
    target_mv = base_mv[3 : 3 + length]
    try:
        if buf_kind == _KIND_TYPED_U32 and length > 0 and (length % 4) == 0:
            u32_dest = target_mv.cast("I")
            try:
                n = h.bar_mem.read_into(offset, u32_dest)
            finally:
                u32_dest.release()
        else:
            n = h.bar_mem.read_into(offset, target_mv)
    finally:
        target_mv.release()
        base_mv.release()

    assert n == length
    assert guard[:3] == b"\xcc\xcc\xcc"
    assert guard[3 : 3 + length] == h.ref[offset : offset + length]
    assert guard[3 + length :] == b"\xcc" * 5
    assert (h.transport.tlp_writes, h.transport.tlp_bytes_written) == (0, 0)


@st.composite
def _bar_operations(
    draw: st.DrawFn,
) -> list[tuple[str, int, bytes, int]]:
    count = draw(st.integers(min_value=1, max_value=20))
    ops: list[tuple[str, int, bytes, int]] = []
    for _ in range(count):
        op_type = draw(st.sampled_from(("write", "read", "read_into")))
        offset = draw(st.integers(min_value=0, max_value=_BAR_SIZE))
        max_len = min(96, _BAR_SIZE - offset)
        length = draw(st.integers(min_value=0, max_value=max_len))
        payload = draw(st.binary(min_size=length, max_size=length)) if op_type == "write" else b""
        buf_kind = draw(st.integers(min_value=0, max_value=3))
        ops.append((op_type, offset, payload, buf_kind))
    return ops


@given(ops=_bar_operations())
def test_bar_memory_sequence_matches_reference_with_surgical_tlp_bounds(
    ops: list[tuple[str, int, bytes, int]],
) -> None:
    transport = _StrictTlpTransport(_BAR_SIZE, fill=0x5A)
    harness = _BarHarness(
        bar_mem=BarMemory(MmioRegion(bar=_BAR, session=transport)),
        transport=transport,
        ref=bytearray(transport.backing),
    )

    for op_type, offset, payload, buf_kind in ops:
        transport.reset_counters()
        if op_type == "write":
            _verify_write_step(harness, offset, payload, buf_kind)
        elif op_type == "read":
            _verify_read_step(harness, offset, buf_kind)
        else:
            _verify_read_into_step(harness, offset, buf_kind)


def test_bar_memory_rejects_invalid_views_and_accepts_zero_byte_2d_view() -> None:
    transport = _StrictTlpTransport(_BAR_SIZE)
    bar_mem = BarMemory(MmioRegion(bar=_BAR, session=transport).view(16, 64))
    assert bar_mem.size == 64

    strided_mv = memoryview(bytearray(16))[::2]
    try:
        with pytest.raises(TypeError, match="C-contiguous"):
            bar_mem.write(0, strided_mv)
        with pytest.raises(TypeError, match="C-contiguous"):
            bar_mem.read_into(0, strided_mv)
    finally:
        strided_mv.release()

    fortran = np.asfortranarray(np.arange(6, dtype=np.uint8).reshape(2, 3))
    fortran_mv = memoryview(cast("bytes", cast("object", fortran)))
    try:
        with pytest.raises(TypeError, match="C-contiguous"):
            bar_mem.write(0, fortran_mv)
        with pytest.raises(TypeError, match="C-contiguous"):
            bar_mem.read_into(0, fortran_mv)
    finally:
        fortran_mv.release()

    obj_arr = np.array([object(), object()], dtype=object)
    obj_mv = memoryview(cast("bytes", cast("object", obj_arr)))
    try:
        with pytest.raises(TypeError, match="object-pointer"):
            bar_mem.write(0, obj_mv)
    finally:
        obj_mv.release()

    with pytest.raises(TypeError, match="writable"):
        bar_mem.read_into(0, memoryview(b"abcd"))
    with pytest.raises(TypeError, match="writable"):
        bar_mem.read_into(0, memoryview(b""))

    empty_2d = np.zeros((0, 4), dtype=np.float32)
    empty_mv = memoryview(cast("bytearray", cast("object", empty_2d)))
    try:
        bar_mem.write(0, empty_mv)
        assert bar_mem.read_into(0, empty_mv) == 0
    finally:
        empty_mv.release()
    assert (transport.tlp_reads, transport.tlp_writes) == (0, 0)


def test_bar_memory_releases_buffer_exports_on_bounds_and_transport_errors() -> None:
    transport = _StrictTlpTransport(_BAR_SIZE)
    bar_mem = BarMemory(MmioRegion(bar=_BAR, session=transport).view(16, 64))

    src_ba = bytearray(b"hello world!")
    with pytest.raises(MmioBoundsError):
        bar_mem.write(60, src_ba)
    src_ba.append(0x21)

    dst_ba = bytearray(16)
    with pytest.raises(MmioBoundsError):
        bar_mem.read_into(56, dst_ba)
    dst_ba.append(0x00)

    transport.fail_next = True
    retry_ba = bytearray(8)
    with pytest.raises(PciMemoryError):
        bar_mem.read_into(0, retry_ba)
    retry_ba.clear()
