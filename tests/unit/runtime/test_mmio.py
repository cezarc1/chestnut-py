import ctypes
import struct
from dataclasses import FrozenInstanceError
from typing import TYPE_CHECKING, cast

import pytest

from chestnut_pci.usb import (
    _ContextPointer,
    _DeviceListPointer,
    _DevicePointer,
    _HandlePointer,
    _LibusbContext,
    _LibusbDevice,
    _LibusbDeviceHandle,
)
from chestnut_runtime import (
    ASM24_SRAM_DMA_BASE,
    ASM24_SRAM_SIZE,
    BridgeDmaScratch,
    LibUsbError,
    MmioAlignmentError,
    MmioBoundsError,
    MmioError,
    PciBarInfo,
    PciBarNotFoundError,
    PciMemoryError,
    UsbBulkTransferError,
    UsbDeviceInfo,
    UsbSession,
    UsbSessionClosedError,
    get_mmio_region,
)

if TYPE_CHECKING:
    from ctypes import _CArgObject, _Pointer

    from chestnut_pci.usb import _LibusbApi

_CHUNK_SIZE = 1 << 20
_CONTROL_OUT = 0x40
_CONTROL_IN = 0xC0
_PCIE_REQUEST = 0xF0
_BULK_OUT = 0x02
_BULK_IN = 0x81
_ERROR_CODE = -6
_MISSING_BAR_INDEX = 2
_DEVICE_INFO = UsbDeviceInfo(0xADD1, 0x0001, 2, 7, "Chestnut adapter")
_BAR = PciBarInfo(index=5, base=0x1_0000_1000, size=0x1000, prefetch=False, is_64bit=False)


class _FakeLibusb:
    def __init__(
        self,
        *,
        bulk_in_data: bytes = b"",
        short_bulk_endpoint: int | None = None,
        fail_operation: str | None = None,
    ) -> None:
        self.bulk_in_data = bulk_in_data
        self.short_bulk_endpoint = short_bulk_endpoint
        self.fail_operation = fail_operation
        self.control_calls: list[tuple[int, int, int, int, bytes, int]] = []
        self.bulk_calls: list[tuple[int, bytes, int, int]] = []
        self.cleanup: list[str] = []
        self._bulk_in_offset = 0

    def libusb_control_transfer(  # noqa: PLR0913, PLR0917 - libusb C signature
        self,
        handle: "_Pointer[_LibusbDeviceHandle]",
        request_type: int,
        request: int,
        value: int,
        index: int,
        data: ctypes.Array[ctypes.c_ubyte],
        length: int,
        timeout: int,
    ) -> int:
        assert handle
        if self.fail_operation == "libusb_control_transfer":
            return _ERROR_CODE
        self.control_calls.append(
            (request_type, request, value, index, bytes(data[:length]), timeout),
        )
        if request_type == _CONTROL_IN:
            ctypes.memmove(data, b"\0" * length, length)
        return length

    def libusb_bulk_transfer(  # noqa: PLR0913, PLR0917 - libusb C signature
        self,
        handle: "_Pointer[_LibusbDeviceHandle]",
        endpoint: int,
        data: ctypes.Array[ctypes.c_ubyte],
        length: int,
        transferred: "_CArgObject",
        timeout: int,
    ) -> int:
        assert handle
        if self.fail_operation == "libusb_bulk_transfer":
            return _ERROR_CODE
        actual = max(0, length - 1) if endpoint == self.short_bulk_endpoint else length
        if endpoint == _BULK_OUT:
            self.bulk_calls.append((endpoint, bytes(data[:length]), length, timeout))
        else:
            self.bulk_calls.append((endpoint, b"", length, timeout))
            response = self.bulk_in_data[self._bulk_in_offset : self._bulk_in_offset + actual]
            assert len(response) == actual
            ctypes.memmove(data, response, actual)
            self._bulk_in_offset += actual
        output = ctypes.cast(transferred, ctypes.POINTER(ctypes.c_int))
        output.contents.value = actual
        return 0

    def libusb_release_interface(
        self,
        handle: "_Pointer[_LibusbDeviceHandle]",
        interface_number: int,
    ) -> int:
        assert handle
        assert interface_number == 0
        self.cleanup.append("release")
        return 0

    def libusb_close(self, handle: "_Pointer[_LibusbDeviceHandle]") -> None:
        assert handle
        self.cleanup.append("close")

    def libusb_free_device_list(
        self,
        devices: "_Pointer[_Pointer[_LibusbDevice]]",
        unref_devices: int,
    ) -> None:
        assert devices
        assert unref_devices == 1
        self.cleanup.append("free")

    def libusb_exit(self, context: "_Pointer[_LibusbContext]") -> None:
        assert context
        self.cleanup.append("exit")


def _open_fake_session(fake: _FakeLibusb) -> UsbSession:
    device_list = (_DevicePointer * 1)(_DevicePointer(_LibusbDevice()))
    return UsbSession(
        _DEVICE_INFO,
        cast("_LibusbApi", fake),
        _ContextPointer(_LibusbContext()),
        ctypes.cast(device_list, _DeviceListPointer),
        _HandlePointer(_LibusbDeviceHandle()),
    )


def _memory_header(
    address: int,
    size: int,
    *,
    write: bool,
) -> tuple[int, int, int, int, bytes, int]:
    return (
        _CONTROL_OUT,
        _PCIE_REQUEST,
        (0x60 if write else 0x20) | (0x0F << 8),
        1 if write else 2,
        struct.pack("<III", address & 0xFFFFFFFF, address >> 32, size // 4),
        5000,
    )


def _memory_operation(session: UsbSession, size: int, *, write: bool) -> None:
    if write:
        session.pcie_mem_write(_BAR.base, b"\0" * size)
    else:
        session.pcie_mem_read(_BAR.base, size)


def test_memory_write_uses_exact_mode1_headers_chunks_and_bulk_out() -> None:
    fake = _FakeLibusb()
    payload = bytes(_CHUNK_SIZE) + struct.pack("<II", 0x04030201, 0x08070605)
    address = 0x1_0000_0004

    with _open_fake_session(fake) as session:
        session.pcie_mem_write(address, payload)

    assert fake.control_calls == [
        _memory_header(address, _CHUNK_SIZE, write=True),
        _memory_header(address + _CHUNK_SIZE, 8, write=True),
    ]
    assert fake.bulk_calls == [
        (_BULK_OUT, payload[:_CHUNK_SIZE], _CHUNK_SIZE, 1000),
        (_BULK_OUT, payload[_CHUNK_SIZE:], 8, 1000),
    ]


def test_memory_read_uses_exact_mode2_headers_chunks_and_bulk_in() -> None:
    first_chunk = bytes([0xA5]) * _CHUNK_SIZE
    last_chunk = struct.pack("<II", 0x04030201, 0x08070605)
    fake = _FakeLibusb(bulk_in_data=first_chunk + last_chunk)
    address = 0x2_0000_0000

    with _open_fake_session(fake) as session:
        result = session.pcie_mem_read(address, len(first_chunk) + len(last_chunk))

    assert result == first_chunk + last_chunk
    assert fake.control_calls == [
        _memory_header(address, _CHUNK_SIZE, write=False),
        _memory_header(address + _CHUNK_SIZE, 8, write=False),
    ]
    assert fake.bulk_calls == [
        (_BULK_IN, b"", _CHUNK_SIZE, 30000),
        (_BULK_IN, b"", 8, 30000),
    ]


@pytest.mark.parametrize(
    ("endpoint", "write", "expected", "actual"),
    [(_BULK_OUT, True, 8, 7), (_BULK_IN, False, 8, 7)],
)
def test_short_bulk_transfer_is_typed_and_session_cleanup_is_balanced(
    endpoint: int,
    *,
    write: bool,
    expected: int,
    actual: int,
) -> None:
    fake = _FakeLibusb(
        bulk_in_data=b"\0" * 7,
        short_bulk_endpoint=endpoint,
    )

    with _open_fake_session(fake) as session, pytest.raises(UsbBulkTransferError) as caught:
        _memory_operation(session, 8, write=write)

    assert caught.value.endpoint == endpoint
    assert caught.value.expected == expected
    assert caught.value.actual == actual
    assert fake.cleanup == ["release", "close", "free", "exit"]


@pytest.mark.parametrize("write", [True, False])
def test_negative_bulk_status_preserves_typed_libusb_error(*, write: bool) -> None:
    fake = _FakeLibusb(fail_operation="libusb_bulk_transfer")

    with _open_fake_session(fake) as session, pytest.raises(LibUsbError) as caught:
        _memory_operation(session, 4, write=write)

    assert caught.value.operation == "libusb_bulk_transfer"
    assert caught.value.code == _ERROR_CODE
    assert fake.cleanup == ["release", "close", "free", "exit"]


@pytest.mark.parametrize(
    ("address", "size"),
    [(2, 4), (0, 2), (-4, 4), (0xFFFF_FFFF_FFFF_FFFC, 8)],
)
def test_memory_requests_validate_alignment_and_64_bit_bounds(address: int, size: int) -> None:
    fake = _FakeLibusb()

    with _open_fake_session(fake) as session:
        with pytest.raises(PciMemoryError):
            session.pcie_mem_read(address, size)
        with pytest.raises(PciMemoryError):
            session.pcie_mem_write(address, b"\0" * size if size >= 0 else b"")

    assert fake.control_calls == []
    assert fake.bulk_calls == []


def test_closed_session_rejects_memory_and_region_operations() -> None:
    fake = _FakeLibusb()
    session = _open_fake_session(fake)
    region = get_mmio_region(session, (_BAR,), 5)
    session.close()

    with pytest.raises(UsbSessionClosedError):
        session.pcie_mem_read(_BAR.base, 4)
    with pytest.raises(UsbSessionClosedError):
        session.pcie_mem_write(_BAR.base, b"\0" * 4)
    with pytest.raises(UsbSessionClosedError):
        region.read_u32(0)
    with pytest.raises(UsbSessionClosedError):
        region.write_u32(0, 0)

    assert fake.control_calls == []
    assert fake.bulk_calls == []
    assert fake.cleanup == ["release", "close", "free", "exit"]


def test_region_lookup_is_frozen_and_missing_bar_is_typed() -> None:
    fake = _FakeLibusb()
    other_bar = PciBarInfo(0, 0x10000000, 0x1000, prefetch=False, is_64bit=False)

    with _open_fake_session(fake) as session:
        region = get_mmio_region(session, (other_bar, _BAR), 5)
        assert region.bar is _BAR
        assert region.session is session
        assert not hasattr(region, "__dict__")
        with pytest.raises(FrozenInstanceError):
            setattr(region, "bar", other_bar)  # noqa: B010 - verify runtime immutability
        with pytest.raises(PciBarNotFoundError, match="BAR2") as caught:
            get_mmio_region(session, (other_bar, _BAR), _MISSING_BAR_INDEX)

    assert caught.value.bar_index == _MISSING_BAR_INDEX


def test_region_bytes_and_u32_access_use_bar_relative_little_endian_transfers() -> None:
    expected_u32 = 0xA1B2C3D4
    read_data = struct.pack("<II", 0x12345678, expected_u32)
    fake = _FakeLibusb(bulk_in_data=read_data)

    with _open_fake_session(fake) as session:
        region = get_mmio_region(session, (_BAR,), 5)
        region.write(4, struct.pack("<I", 0x01020304))
        region.write_u32(8, 0x11223344)
        assert region.read(12, 4) == read_data[:4]
        assert region.read_u32(16) == expected_u32

    assert [call[2] for call in fake.control_calls] == [0x0F60, 0x0F60, 0x0F20, 0x0F20]
    assert [struct.unpack_from("<I", call[4])[0] for call in fake.control_calls] == [
        0x1004,
        0x1008,
        0x100C,
        0x1010,
    ]
    assert fake.bulk_calls == [
        (_BULK_OUT, struct.pack("<I", 0x01020304), 4, 1000),
        (_BULK_OUT, struct.pack("<I", 0x11223344), 4, 1000),
        (_BULK_IN, b"", 4, 30000),
        (_BULK_IN, b"", 4, 30000),
    ]


def test_region_u32_access_below_4_gib_uses_32bit_memory_formats() -> None:
    register_bar = PciBarInfo(5, 0x1000_0000, 0x80000, prefetch=False, is_64bit=False)
    fake = _FakeLibusb(bulk_in_data=struct.pack("<I", 0xA1B2C3D4))

    with _open_fake_session(fake) as session:
        region = get_mmio_region(session, (register_bar,), 5)
        assert region.read_u32(0x7FFFC) == 0xA1B2C3D4
        region.write_u32(0x10, 0x11223344)

    assert fake.control_calls == [
        (_CONTROL_OUT, _PCIE_REQUEST, 0x0F00, 2, struct.pack("<III", 0x1007_FFFC, 0, 1), 5000),
        (_CONTROL_OUT, _PCIE_REQUEST, 0x0F40, 1, struct.pack("<III", 0x1000_0010, 0, 1), 5000),
    ]


@pytest.mark.parametrize(
    ("offset", "size", "error_type"),
    [
        (-4, 4, MmioBoundsError),
        (0, -4, MmioBoundsError),
        (_BAR.size - 4, 8, MmioBoundsError),
        (_BAR.size + 4, 0, MmioBoundsError),
        (2, 4, MmioAlignmentError),
        (0, 2, MmioAlignmentError),
    ],
)
def test_region_rejects_out_of_bounds_and_unaligned_ranges(
    offset: int,
    size: int,
    error_type: type[MmioError],
) -> None:
    fake = _FakeLibusb()

    with _open_fake_session(fake) as session:
        region = get_mmio_region(session, (_BAR,), 5)
        with pytest.raises(error_type):
            region.read(offset, size)
        if size >= 0:
            with pytest.raises(error_type):
                region.write(offset, b"\0" * size)

    assert fake.control_calls == []
    assert fake.bulk_calls == []


def test_region_u32_alignment_bounds_and_value_are_checked() -> None:
    fake = _FakeLibusb()

    with _open_fake_session(fake) as session:
        region = get_mmio_region(session, (_BAR,), 5)
        with pytest.raises(MmioAlignmentError):
            region.read_u32(2)
        with pytest.raises(MmioAlignmentError):
            region.write_u32(2, 0)
        with pytest.raises(MmioBoundsError):
            region.read_u32(_BAR.size)
        with pytest.raises(MmioError, match="u32 value"):
            region.write_u32(0, 0x1_0000_0000)
        assert region.read(_BAR.size, 0) == b""
        region.write(_BAR.size, b"")

    assert fake.control_calls == []
    assert fake.bulk_calls == []


def test_zero_copy_mem_read_into_and_writable_vs_readonly_mem_write() -> None:
    first_chunk = bytes([0x5C]) * _CHUNK_SIZE
    tail_chunk = struct.pack("<II", 0x11223344, 0x55667788)
    expected = first_chunk + tail_chunk
    fake = _FakeLibusb(bulk_in_data=expected)
    address = 0x4_0000_0000

    with _open_fake_session(fake) as session:
        dest = bytearray(len(expected))
        n = session.pcie_mem_read_into(address, dest)
        assert n == len(expected)
        assert bytes(dest) == expected
        # Zero-copy writable bytearray write never needs to allocate _stage_buf.
        session.pcie_mem_write(address, dest)
        assert session._stage_buf is None
        # Read-only bytes write stages through reusable 1 MiB _stage_buf.
        session.pcie_mem_write(address, expected)
        assert session._stage_buf is not None

        with pytest.raises(TypeError, match="writable"):
            session.pcie_mem_read_into(address, memoryview(b"1234"))
        with pytest.raises(TypeError, match="writable"):
            session.pcie_mem_read_into(address, memoryview(b""))

    assert session._stage_buf is None
    assert session._ctrl_mv is None


def test_usb_bulk_error_releases_buffer_export() -> None:
    short_fake = _FakeLibusb(bulk_in_data=b"\x00" * 7, short_bulk_endpoint=_BULK_IN)
    read_buf = bytearray(8)
    with _open_fake_session(short_fake) as session, pytest.raises(UsbBulkTransferError):
        session.pcie_mem_read_into(_BAR.base, read_buf)
    read_buf.append(0xAA)
    read_buf.clear()

    err_fake = _FakeLibusb(fail_operation="libusb_bulk_transfer")
    write_buf = bytearray(b"12345678")
    with _open_fake_session(err_fake) as session, pytest.raises(LibUsbError):
        session.pcie_mem_write(_BAR.base, write_buf)
    write_buf.append(0xBB)
    write_buf.clear()


def test_bridge_dma_scratch_sram_write_and_sram_read_framing_and_bounds() -> None:
    sector_reply = b"hello-sram" + b"\x99" * (512 - 10)
    fake = _FakeLibusb(bulk_in_data=sector_reply)

    with _open_fake_session(fake) as session:
        assert isinstance(session, BridgeDmaScratch)
        assert session.sram_dma_base == ASM24_SRAM_DMA_BASE == 0x200000
        assert session.sram_size == ASM24_SRAM_SIZE == 0x80000

        session.sram_write(b"", slot_start=0)
        assert session.sram_read(0, slot_start=0) == b""
        assert fake.control_calls == []

        session.sram_write(bytearray(b"abc"), slot_start=2)
        out = session.sram_read(10, slot_start=3)
        assert out == b"hello-sram"

        # Slot 31 is at 31 * 0x4000 = 0x7C000 (16 KiB remaining); 16 KiB + 512 B overflows 512 KiB.
        with pytest.raises(PciMemoryError, match="SRAM"):
            session.sram_write(b"\x00" * (0x4000 + 1), slot_start=31)
        with pytest.raises(PciMemoryError, match="SRAM"):
            session.sram_read(0x4000 + 1, slot_start=31)
        with pytest.raises(PciMemoryError, match="SRAM"):
            session.sram_read(512, slot_start=32)
        with pytest.raises(PciMemoryError, match="slot_start"):
            session.sram_read(512, slot_start=-1)

    assert fake.control_calls == [
        (_CONTROL_OUT, 0xF2, 1, 2 | (1 << 8), b"", 1000),
        (_CONTROL_OUT, 0xF2, 1 | 0x8000, 3 | (1 << 8), b"", 1000),
    ]
    assert fake.bulk_calls == [
        (_BULK_OUT, b"abc" + b"\x00" * 509, 512, 1000),
        (_BULK_IN, b"", 512, 30000),
    ]


def test_mmio_region_u64_read_into_and_nested_views() -> None:
    expected_qword = 0x0123_4567_89AB_CDEF
    fake = _FakeLibusb(
        bulk_in_data=struct.pack("<Q", expected_qword) + b"\x10\x20\x30\x40",
    )

    with _open_fake_session(fake) as session:
        region = get_mmio_region(session, (_BAR,), 5)
        sub = region.view(0x100, 0x80)
        nested = sub.view(0x20, 0x40)
        assert nested.size == 0x40
        assert nested.bus_address == _BAR.base + 0x120

        nested.write_u64(0x08, expected_qword)
        assert nested.read_u64(0x10) == expected_qword

        buf = bytearray(4)
        assert nested.read_into(0x18, buf) == 4
        assert bytes(buf) == b"\x10\x20\x30\x40"
        nested.write(0x1C, memoryview(buf))

        with pytest.raises(MmioError, match="u64 value"):
            nested.write_u64(0, -1)
        with pytest.raises(MmioError, match="u64 value"):
            nested.write_u64(0, 1 << 64)
        with pytest.raises(MmioBoundsError):
            nested.read_u64(0x3C)
        with pytest.raises(MmioBoundsError):
            sub.view(0x60, 0x40)
        with pytest.raises(MmioAlignmentError):
            region.view(2, 8)
        with pytest.raises(MmioAlignmentError):
            region.view(0, 6)

    assert [struct.unpack_from("<II", call[4])[0] for call in fake.control_calls] == [
        (_BAR.base + 0x128) & 0xFFFF_FFFF,
        (_BAR.base + 0x130) & 0xFFFF_FFFF,
        (_BAR.base + 0x138) & 0xFFFF_FFFF,
        (_BAR.base + 0x13C) & 0xFFFF_FFFF,
    ]
    assert fake.bulk_calls[0] == (_BULK_OUT, struct.pack("<Q", expected_qword), 8, 1000)
