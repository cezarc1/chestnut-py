import ctypes
import dataclasses
import struct
import sys
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest

from chestnut_pci import (
    ASM24_CQ_DMA_BASE,
    ASM24_D2H_CHUNK_SIZE,
    ASM24_FENCE_XDATA_ADDR,
    ASM24_H2D_CHUNK_SIZE,
    ASM24_SRAM_DMA_BASE,
    ASM24_SRAM_HALF_SIZE,
    ASM24_SRAM_SECTOR_SIZE,
    ASM24_SRAM_SIZE,
    ASM24_SRAM_SLOT_SIZE,
    ASM24_SYS_DMA_BASE,
    Asm24BulkDma,
    Asm24D2hChunk,
    Asm24H2dChunk,
    BridgeDmaScratch,
    LibUsbError,
    PciMemoryError,
    UsbBulkTransferError,
    UsbDeviceInfo,
    UsbSession,
    asm24_sentinel,
    open_usb_session,
    plan_asm24_d2h_chunks,
    plan_asm24_h2d_chunks,
)
from chestnut_pci.usb import (
    LibusbErrorCode,
    LibusbTransferStatus,
    LibusbTransferType,
    _ContextPointer,
    _DeviceListPointer,
    _DevicePointer,
    _HandlePointer,
    _LibusbContext,
    _LibusbDevice,
    _LibusbDeviceHandle,
    _LibusbTransfer,
    _Timeval,
)
from chestnut_pci.usb_session import DeviceDisconnectedError

if TYPE_CHECKING:
    from collections.abc import Callable
    from ctypes import _CArgObject, _Pointer

_CONTROL_OUT = 0x40
_CONTROL_IN = 0xC0
_BULK_OUT = 0x02
_BULK_IN = 0x81
_MEMORY_WRITE_MODE = 1
_MEMORY_READ_MODE = 2
_FOUR_GIB = 1 << 32
_MEMORY_CHUNK = 1 << 20

_DEVICE = UsbDeviceInfo(
    vendor_id=0xADD1,
    product_id=0x0001,
    bus_number=2,
    device_address=7,
    product="Chestnut ASM2464PD",
)


@dataclass
class _ArmedWindow:
    is_read: bool
    sectors: int
    slot_start: int
    slots: int


class _AsyncFakeLibusb:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.control_calls: list[tuple[int, int, int, int, bytes, int]] = []
        self.clear_halt_endpoints: list[int] = []
        self.xdata = bytearray(0x10000)
        self.sram = bytearray(ASM24_SRAM_SIZE)

        self._context = _ContextPointer(_LibusbContext())
        self._device = _DevicePointer(_LibusbDevice())
        self._device_list = (_DevicePointer * 2)(self._device)
        self._handle_obj = _LibusbDeviceHandle()
        self._allocated_transfers: dict[int, _LibusbTransfer] = {}
        self.freed_transfer_addrs: list[int] = []
        self._submission_ids: dict[int, int] = {}
        self._cancelled_addrs: set[int] = set()

        self.armed_out: deque[_ArmedWindow] = deque()
        self.armed_in: deque[_ArmedWindow] = deque()
        self.in_flight: list[_Pointer[_LibusbTransfer]] = []
        self.max_concurrent_in_flight = 0

        self.gpu_consumed_chunks: list[tuple[int, bytes, int]] = []
        self._batch_consumed = 0
        self.fence_lag = 1
        self.stall_fence_at_poll: dict[int, int] = {}
        self._fence_polls = 0
        self.reentrant_complete_on_control = False
        self.interrupt_next_event_pump = False

        self.fail_alloc_at: int | None = None
        self._alloc_count = 0
        self.fail_submit_at: int | None = None
        self._submit_count = 0
        self.submit_error_code = -1
        self.complete_status_at: dict[int, int] = {}
        self.short_transfer_at: set[int] = set()
        self.never_complete_submissions: set[int] = set()
        self.ignore_cancel: bool = False
        self.disconnect_on_cancel = False
        self.fail_bulk_in_code: int | None = None
        self.short_bulk_in = False
        self.pending_memory_reads = 0
        self.on_gpu_ready_for_d2h: Callable[[int, bytearray], None] | None = None

    def libusb_init(self, context: "_CArgObject") -> int:
        self.calls.append("libusb_init")
        out = ctypes.cast(context, ctypes.POINTER(_ContextPointer))
        out[0] = self._context
        return 0

    def libusb_exit(self, context: "_Pointer[_LibusbContext]") -> None:
        assert bool(context)
        self.calls.append("libusb_exit")

    def libusb_get_device_list(
        self,
        context: "_Pointer[_LibusbContext]",
        devices: "_CArgObject",
    ) -> int:
        assert bool(context)
        self.calls.append("libusb_get_device_list")
        out = ctypes.cast(devices, ctypes.POINTER(_DeviceListPointer))
        out[0] = ctypes.cast(self._device_list, _DeviceListPointer)
        return 1

    def libusb_free_device_list(
        self,
        devices: "_Pointer[_Pointer[_LibusbDevice]]",
        unref_devices: int,
    ) -> None:
        assert bool(devices)
        assert unref_devices == 1
        self.calls.append("libusb_free_device_list")

    def libusb_get_bus_number(self, device: "_Pointer[_LibusbDevice]") -> int:
        assert bool(device)
        return _DEVICE.bus_number

    def libusb_get_device_address(self, device: "_Pointer[_LibusbDevice]") -> int:
        assert bool(device)
        return _DEVICE.device_address

    def libusb_open(self, device: "_Pointer[_LibusbDevice]", handle: "_CArgObject") -> int:
        assert bool(device)
        self.calls.append("libusb_open")
        out = ctypes.cast(handle, ctypes.POINTER(_HandlePointer))
        out[0] = _HandlePointer(self._handle_obj)
        return 0

    def libusb_close(self, handle: "_Pointer[_LibusbDeviceHandle]") -> None:
        assert bool(handle)
        assert not self.in_flight, "closed device handle while async URBs remain in flight"
        self.calls.append("libusb_close")

    def libusb_set_configuration(
        self,
        handle: "_Pointer[_LibusbDeviceHandle]",
        configuration: int,
    ) -> int:
        assert bool(handle)
        assert configuration == 1
        return 0

    def libusb_claim_interface(
        self,
        handle: "_Pointer[_LibusbDeviceHandle]",
        interface_number: int,
    ) -> int:
        assert bool(handle)
        assert interface_number == 0
        return 0

    def libusb_release_interface(
        self,
        handle: "_Pointer[_LibusbDeviceHandle]",
        interface_number: int,
    ) -> int:
        assert bool(handle)
        assert interface_number == 0
        self.calls.append("libusb_release_interface")
        return 0

    def libusb_set_interface_alt_setting(
        self,
        handle: "_Pointer[_LibusbDeviceHandle]",
        interface_number: int,
        alternate_setting: int,
    ) -> int:
        assert bool(handle)
        assert (interface_number, alternate_setting) == (0, 0)
        return 0

    def libusb_alloc_transfer(self, iso_packets: int) -> "_Pointer[_LibusbTransfer]":
        assert iso_packets == 0
        self.calls.append("libusb_alloc_transfer")
        self._alloc_count += 1
        if self.fail_alloc_at == self._alloc_count:
            return ctypes.POINTER(_LibusbTransfer)()
        xfer = _LibusbTransfer()
        addr = ctypes.addressof(xfer)
        self._allocated_transfers[addr] = xfer
        return ctypes.pointer(xfer)

    def libusb_free_transfer(self, transfer: "_Pointer[_LibusbTransfer]") -> None:
        assert bool(transfer)
        addr = ctypes.addressof(transfer.contents)
        assert addr in self._allocated_transfers
        assert all(ctypes.addressof(active.contents) != addr for active in self.in_flight)
        self.calls.append("libusb_free_transfer")
        self.freed_transfer_addrs.append(addr)
        del self._allocated_transfers[addr]

    def libusb_clear_halt(
        self,
        handle: "_Pointer[_LibusbDeviceHandle]",
        endpoint: int,
    ) -> int:
        assert bool(handle)
        self.calls.append("libusb_clear_halt")
        self.clear_halt_endpoints.append(endpoint)
        return 0

    def _retire_oldest_transfer(self, *, cancelled: bool = False) -> bool:
        if not self.in_flight:
            return False
        xfer_ptr = self.in_flight[0]
        xfer = xfer_ptr.contents
        addr = ctypes.addressof(xfer)
        sub_id = self._submission_ids.get(addr, 0)
        if not cancelled and sub_id in self.never_complete_submissions:
            return False
        if self.ignore_cancel and sub_id in self.never_complete_submissions:
            return False
        self.in_flight.pop(0)
        self._cancelled_addrs.discard(addr)

        assert bool(xfer.callback), "libusb_transfer callback must never be NULL"
        assert xfer.endpoint == _BULK_OUT
        assert xfer.type == LibusbTransferType.BULK

        if cancelled:
            xfer.status = LibusbTransferStatus.CANCELLED
            xfer.actual_length = 0
            xfer.callback(xfer_ptr)
            return True

        status = self.complete_status_at.get(sub_id, LibusbTransferStatus.COMPLETED)
        window = self.armed_out.popleft()
        wire_bytes = ctypes.string_at(xfer.buffer, xfer.length)
        assert xfer.length == window.sectors * ASM24_SRAM_SECTOR_SIZE
        sram_start = window.slot_start * ASM24_SRAM_SLOT_SIZE
        sram_end = sram_start + xfer.length

        if status == LibusbTransferStatus.COMPLETED and sub_id not in self.short_transfer_at:
            self.sram[sram_start:sram_end] = wire_bytes
            xfer.status = LibusbTransferStatus.COMPLETED
            xfer.actual_length = xfer.length
            sentinel = struct.unpack_from("<I", self.sram, sram_end - 4)[0]
            if (sentinel & 0xFF000000) == 0x51000000:
                chunk_idx = sentinel & 0x00FFFFFF
                self.gpu_consumed_chunks.append(
                    (chunk_idx, bytes(self.sram[sram_start:sram_end]), sentinel)
                )
                self._batch_consumed += 1
                # Clear SRAM sentinel just as SDMA0 WRITE_LINEAR does.
                struct.pack_into("<I", self.sram, sram_end - 4, 0)
                visible_fence = max(0, self._batch_consumed - self.fence_lag)
                struct.pack_into("<I", self.xdata, ASM24_FENCE_XDATA_ADDR, visible_fence)
        elif sub_id in self.short_transfer_at:
            xfer.status = LibusbTransferStatus.COMPLETED
            xfer.actual_length = max(0, xfer.length - ASM24_SRAM_SECTOR_SIZE)
        else:
            xfer.status = status
            xfer.actual_length = 0

        xfer.callback(xfer_ptr)
        return True

    def _advance_gpu_fence(self) -> None:
        self._fence_polls += 1
        forced = self.stall_fence_at_poll.get(self._fence_polls)
        if forced is not None:
            struct.pack_into("<I", self.xdata, ASM24_FENCE_XDATA_ADDR, forced)
            return
        struct.pack_into(
            "<I",
            self.xdata,
            ASM24_FENCE_XDATA_ADDR,
            self._batch_consumed,
        )

    def libusb_submit_transfer(self, transfer: "_Pointer[_LibusbTransfer]") -> int:
        assert bool(transfer)
        self.calls.append("libusb_submit_transfer")
        self._submit_count += 1
        if self.fail_submit_at == self._submit_count:
            return self.submit_error_code
        xfer = transfer.contents
        assert bool(xfer.callback), "libusb_transfer callback must never be NULL"
        addr = ctypes.addressof(xfer)
        assert all(ctypes.addressof(active.contents) != addr for active in self.in_flight)
        self._submission_ids[addr] = self._submit_count
        self._cancelled_addrs.discard(addr)
        self.in_flight.append(transfer)
        self.max_concurrent_in_flight = max(self.max_concurrent_in_flight, len(self.in_flight))
        return 0

    def libusb_cancel_transfer(self, transfer: "_Pointer[_LibusbTransfer]") -> int:
        assert bool(transfer)
        self.calls.append("libusb_cancel_transfer")
        if self.disconnect_on_cancel:
            self.in_flight.clear()
            self._cancelled_addrs.clear()
            return LibusbErrorCode.NO_DEVICE
        addr = ctypes.addressof(transfer.contents)
        for idx, active in enumerate(self.in_flight):
            if ctypes.addressof(active.contents) == addr:
                cancelled = self.in_flight.pop(idx)
                self._cancelled_addrs.add(addr)
                self.in_flight.insert(0, cancelled)
                return 0
        return LibusbErrorCode.NOT_FOUND

    def libusb_handle_events_timeout_completed(
        self,
        context: "_Pointer[_LibusbContext]",
        tv: "_CArgObject",
        completed: "_CArgObject",
    ) -> int:
        assert bool(context)
        self.calls.append("libusb_handle_events_timeout_completed")
        tv_ptr = ctypes.cast(tv, ctypes.POINTER(_Timeval))
        assert tv_ptr.contents.tv_sec >= 0
        assert tv_ptr.contents.tv_usec >= 0
        if self.interrupt_next_event_pump:
            self.interrupt_next_event_pump = False
            return LibusbErrorCode.INTERRUPTED
        if self.disconnect_on_cancel:
            return LibusbErrorCode.NO_DEVICE
        comp_ptr = ctypes.cast(completed, ctypes.POINTER(ctypes.c_int))
        if comp_ptr.contents.value != 0:
            return 0
        if self.in_flight:
            head_addr = ctypes.addressof(self.in_flight[0].contents)
            is_cancelled = head_addr in self._cancelled_addrs
            self._retire_oldest_transfer(cancelled=is_cancelled)
        return 0

    def _arm_f2_window(self, value: int, index: int) -> None:
        win = _ArmedWindow(
            is_read=bool(value & 0x8000),
            sectors=value & 0x7FFF,
            slot_start=index & 0xFF,
            slots=(index >> 8) & 0xFF,
        )
        if win.is_read:
            self.armed_in.append(win)
        else:
            self.armed_out.append(win)

    def _pcie_f0(
        self,
        request_type: int,
        index: int,
        data: ctypes.Array[ctypes.c_ubyte],
        length: int,
    ) -> int:
        if request_type == _CONTROL_OUT and index == _MEMORY_READ_MODE:
            self.pending_memory_reads += 1
        if request_type == _CONTROL_IN:
            ctypes.memmove(data, struct.pack("<I4B", 0, 0, 0, 0, 0), length)
        return length

    def libusb_control_transfer(  # noqa: PLR0913, PLR0917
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
        assert bool(handle)
        payload = bytes(data[:length]) if request_type == _CONTROL_OUT else b""
        self.control_calls.append((request_type, request, value, index, payload, timeout))

        if self.reentrant_complete_on_control and self.in_flight:
            self._retire_oldest_transfer(cancelled=False)

        if request_type == _CONTROL_IN and request == 0xE4:
            if value == ASM24_FENCE_XDATA_ADDR and length == 1:
                if not self.reentrant_complete_on_control and len(self.in_flight) == 2:
                    self._retire_oldest_transfer(cancelled=False)
                self._advance_gpu_fence()
            ctypes.memmove(data, bytes(self.xdata[value : value + length]), length)
            return length

        if request_type == _CONTROL_OUT and request == 0xE5:
            assert length == 0
            self.xdata[value] = index & 0xFF
            if value == ASM24_FENCE_XDATA_ADDR:
                self._batch_consumed = index & 0xFF
            return 0

        if request_type == _CONTROL_OUT and request == 0xF2:
            assert length == 0
            self._arm_f2_window(value, index)
            return 0

        if request == 0xF0:
            return self._pcie_f0(request_type, index, data, length)

        msg = f"Unexpected control transfer (0x{request_type:02X}, 0x{request:02X})"
        raise AssertionError(msg)

    def libusb_bulk_transfer(  # noqa: PLR0913, PLR0917
        self,
        handle: "_Pointer[_LibusbDeviceHandle]",
        endpoint: int,
        data: ctypes.Array[ctypes.c_ubyte],
        length: int,
        transferred: "_CArgObject",
        timeout: int,
    ) -> int:
        assert bool(handle)
        assert timeout > 0
        self.calls.append("libusb_bulk_transfer")
        xfer_out = ctypes.cast(transferred, ctypes.POINTER(ctypes.c_int))
        if endpoint == _BULK_OUT:
            xfer_out[0] = length
            return 0
        assert endpoint == _BULK_IN
        if self.fail_bulk_in_code is not None:
            return self.fail_bulk_in_code
        if self.pending_memory_reads:
            self.pending_memory_reads -= 1
            ctypes.memset(data, 0, length)
            xfer_out[0] = length
            return 0
        window = self.armed_in.popleft()
        assert window.is_read
        assert window.slot_start == 0
        assert window.sectors * ASM24_SRAM_SECTOR_SIZE == length
        if self.short_bulk_in:
            xfer_out[0] = max(0, length - ASM24_SRAM_SECTOR_SIZE)
            return 0
        sram_slice = bytes(self.sram[:length])
        ctypes.memmove(data, sram_slice, length)
        xfer_out[0] = length
        return 0


def _open_session(monkeypatch: pytest.MonkeyPatch, fake: _AsyncFakeLibusb) -> UsbSession:
    monkeypatch.setattr("chestnut_pci.usb_session._load_libusb", lambda: fake)
    return open_usb_session(_DEVICE)


def _pattern_bytes(length: int, seed: int = 17) -> bytes:
    # Linear congruential byte stream that never repeats every 256 B.
    out = bytearray(length)
    state = seed & 0xFFFF_FFFF
    for idx in range(length):
        state = (1664525 * state + 1013904223) & 0xFFFF_FFFF
        out[idx] = (state >> 24) ^ (idx & 0xFF)
    return bytes(out)


def test_libusb_timeval_and_transfer_struct_abi() -> None:
    tv = _Timeval(tv_sec=3, tv_usec=125_000)
    assert (tv.tv_sec, tv.tv_usec) == (3, 125_000)
    expected_usec_type = ctypes.c_int32 if sys.platform == "darwin" else ctypes.c_long
    fields_dict = {entry[0]: entry[1] for entry in _Timeval._fields_}
    assert fields_dict["tv_sec"] is ctypes.c_long
    assert fields_dict["tv_usec"] is expected_usec_type

    field_names = [entry[0] for entry in _LibusbTransfer._fields_]
    assert field_names == [
        "dev_handle",
        "flags",
        "endpoint",
        "type",
        "timeout",
        "status",
        "length",
        "actual_length",
        "callback",
        "user_data",
        "buffer",
        "num_iso_packets",
    ]
    assert (
        LibusbTransferType.BULK,
        LibusbTransferStatus.COMPLETED,
        LibusbTransferStatus.CANCELLED,
        LibusbTransferStatus.STALL,
        LibusbTransferStatus.NO_DEVICE,
        LibusbErrorCode.NOT_FOUND,
        LibusbErrorCode.TIMEOUT,
        LibusbErrorCode.PIPE,
        LibusbErrorCode.INTERRUPTED,
    ) == (2, 0, 3, 4, 5, -5, -7, -9, -10)


def test_constants_sentinel_and_chunk_dataclasses_are_frozen_and_slotted() -> None:
    assert ASM24_SRAM_DMA_BASE == 0x200000
    assert ASM24_SYS_DMA_BASE == 0x820000
    assert ASM24_CQ_DMA_BASE == 0x822000
    assert ASM24_FENCE_XDATA_ADDR == 0xA800
    assert ASM24_SRAM_SIZE == 0x80000
    assert ASM24_SRAM_HALF_SIZE == 0x40000
    assert ASM24_SRAM_SECTOR_SIZE == 512
    assert ASM24_SRAM_SLOT_SIZE == 0x4000
    assert ASM24_H2D_CHUNK_SIZE == 261632
    assert ASM24_D2H_CHUNK_SIZE == 523264

    assert asm24_sentinel(0) == 0x51000000
    assert asm24_sentinel(0x123456) == 0x51123456
    assert asm24_sentinel(0x1_000005) == 0x51000005
    with pytest.raises(ValueError, match="chunk_index"):
        asm24_sentinel(-1)
    with pytest.raises(TypeError, match="chunk_index"):
        asm24_sentinel(True)

    h2d = plan_asm24_h2d_chunks(16)[0]
    d2h = plan_asm24_d2h_chunks(16)[0]
    assert isinstance(h2d, Asm24H2dChunk)
    assert isinstance(d2h, Asm24D2hChunk)
    for item, attr in ((h2d, "size"), (d2h, "first_size")):
        assert not hasattr(item, "__dict__")
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(item, attr, 0)


@pytest.mark.parametrize(
    "total_size",
    [
        0,
        1,
        512,
        16384 - 512,
        16384 - 511,
        16383,
        16384,
        16385,
        ASM24_H2D_CHUNK_SIZE - 1,
        ASM24_H2D_CHUNK_SIZE,
        ASM24_H2D_CHUNK_SIZE + 1,
        ASM24_D2H_CHUNK_SIZE - 1,
        ASM24_D2H_CHUNK_SIZE,
        ASM24_D2H_CHUNK_SIZE + 1,
        300 * ASM24_H2D_CHUNK_SIZE,
    ],
)
def test_plan_asm24_h2d_chunks_geometry_and_invariants(total_size: int) -> None:
    chunks = plan_asm24_h2d_chunks(total_size)
    if total_size == 0:
        assert chunks == ()
        return

    covered = 0
    for i, chunk in enumerate(chunks):
        assert chunk.index == i
        assert chunk.offset == covered
        assert 1 <= chunk.size <= ASM24_H2D_CHUNK_SIZE
        half = i & 1
        half_start = half * ASM24_SRAM_HALF_SIZE
        half_end = (half + 1) * ASM24_SRAM_HALF_SIZE
        assert chunk.wire_size % ASM24_SRAM_SLOT_SIZE == 0
        assert ASM24_SRAM_SLOT_SIZE <= chunk.wire_size <= ASM24_SRAM_HALF_SIZE
        assert chunk.sram_offset == half_end - chunk.wire_size
        assert half_start <= chunk.sram_offset < half_end
        # Payload never overlaps the final 512-byte sentinel sector of its SRAM half.
        assert chunk.sram_offset + chunk.size <= half_end - ASM24_SRAM_SECTOR_SIZE
        assert chunk.sentinel_offset == half_end - 4
        assert chunk.sentinel == asm24_sentinel(i)
        covered += chunk.size
    assert covered == total_size

    shifted = plan_asm24_h2d_chunks(min(total_size, 700_000), base_index=5)
    assert shifted[0].index == 5
    assert shifted[0].sentinel_offset == 2 * ASM24_SRAM_HALF_SIZE - 4


@pytest.mark.parametrize(
    "total_size",
    [
        0,
        1,
        512,
        16383,
        16384,
        16385,
        ASM24_H2D_CHUNK_SIZE - 1,
        ASM24_H2D_CHUNK_SIZE,
        ASM24_H2D_CHUNK_SIZE + 1,
        ASM24_D2H_CHUNK_SIZE - 1,
        ASM24_D2H_CHUNK_SIZE,
        ASM24_D2H_CHUNK_SIZE + 1,
        300 * ASM24_H2D_CHUNK_SIZE,
    ],
)
def test_plan_asm24_d2h_chunks_geometry_and_sentinel_gap(total_size: int) -> None:
    chunks = plan_asm24_d2h_chunks(total_size)
    if total_size == 0:
        assert chunks == ()
        return

    covered = 0
    for i, chunk in enumerate(chunks):
        assert chunk.index == i
        assert chunk.offset == covered
        size = chunk.first_size + chunk.second_size
        assert 1 <= size <= ASM24_D2H_CHUNK_SIZE
        assert chunk.wire_size % ASM24_SRAM_SECTOR_SIZE == 0
        if chunk.second_size == 0:
            assert chunk.first_size == size
            assert chunk.wire_size <= ASM24_H2D_CHUNK_SIZE
        else:
            assert chunk.first_size == ASM24_H2D_CHUNK_SIZE
            assert (
                ASM24_SRAM_HALF_SIZE < chunk.wire_size <= ASM24_SRAM_SIZE - ASM24_SRAM_SECTOR_SIZE
            )
            assert chunk.wire_size >= ASM24_SRAM_HALF_SIZE + chunk.second_size
        assert (
            chunk.slot_count == (chunk.wire_size + ASM24_SRAM_SLOT_SIZE - 1) // ASM24_SRAM_SLOT_SIZE
        )
        assert 1 <= chunk.slot_count <= 32
        covered += size
    assert covered == total_size

    shifted = plan_asm24_d2h_chunks(min(total_size, 700_000), base_index=9)
    assert shifted[0].index == 9


def test_chunk_planners_reject_negative_or_bool_inputs() -> None:
    for fn in (plan_asm24_h2d_chunks, plan_asm24_d2h_chunks):
        with pytest.raises(ValueError, match="total_size"):
            fn(-1)
        with pytest.raises(ValueError, match="base_index"):
            fn(16, base_index=-1)
        with pytest.raises(TypeError, match="total_size"):
            fn(True)
        with pytest.raises(TypeError, match="base_index"):
            fn(16, base_index=False)


def test_xdata_read_and_write_chunking_and_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _AsyncFakeLibusb()
    payload = _pattern_bytes(150, seed=99)

    with _open_session(monkeypatch, fake) as session:
        assert isinstance(session, BridgeDmaScratch)
        assert isinstance(session, Asm24BulkDma)

        assert session.xdata_read(0xA800, 0) == b""
        session.xdata_write(0xA800, b"")
        assert fake.control_calls == []

        session.xdata_write(0xA800, memoryview(bytearray(payload)))
        e5_calls = [c for c in fake.control_calls if c[1] == 0xE5]
        assert len(e5_calls) == 150
        assert e5_calls[0] == (_CONTROL_OUT, 0xE5, 0xA800, payload[0], b"", 1000)
        assert e5_calls[-1] == (_CONTROL_OUT, 0xE5, 0xA800 + 149, payload[-1], b"", 1000)

        read_back = session.xdata_read(0xA800, 150)
        assert read_back == payload
        e4_calls = [c for c in fake.control_calls if c[1] == 0xE4]
        assert [(c[2], len(fake.xdata[c[2] : c[2] + 64])) for c in e4_calls[:2]] == [
            (0xA800, 64),
            (0xA840, 64),
        ]
        assert e4_calls[2][2] == 0xA880

        # Exact upper boundary 0xFFFF (1 byte).
        session.xdata_write(0xFFFF, b"\x7e")
        assert session.xdata_read(0xFFFF, 1) == b"\x7e"

        for bad_addr, bad_size in ((-1, 1), (0x10000, 0), (0, -1), (0xFFFF, 2), (0xFFFE, 3)):
            with pytest.raises(PciMemoryError):
                session.xdata_read(bad_addr, bad_size)
        for bad_addr, bad_data in ((-1, b"a"), (0x10000, b""), (0xFFFF, b"ab")):
            with pytest.raises(PciMemoryError):
                session.xdata_write(bad_addr, bad_data)
        with pytest.raises(TypeError):
            session.xdata_read(True, 1)
        with pytest.raises(TypeError):
            session.xdata_write(False, b"a")


@pytest.mark.parametrize(
    "payload_size",
    [
        1,
        512,
        16383,
        16384,
        16385,
        ASM24_H2D_CHUNK_SIZE - 1,
        ASM24_H2D_CHUNK_SIZE,
        ASM24_H2D_CHUNK_SIZE + 1,
        ASM24_D2H_CHUNK_SIZE + 37,
    ],
)
def test_sram_stream_write_double_buffers_and_reconstructs_exact_payload(
    monkeypatch: pytest.MonkeyPatch,
    payload_size: int,
) -> None:
    fake = _AsyncFakeLibusb()
    payload = _pattern_bytes(payload_size, seed=payload_size)
    chunks = plan_asm24_h2d_chunks(payload_size)
    armed_events: list[int] = []

    with _open_session(monkeypatch, fake) as session:
        # Exercise read-only memoryview input and re-entrant BAR write inside on_armed.
        ro_view = memoryview(payload)

        def _on_armed() -> None:
            # Fence reset 0xE5 must have happened BEFORE on_armed() rings the SDMA doorbell.
            assert fake.xdata[ASM24_FENCE_XDATA_ADDR] == 0
            assert len([c for c in fake.control_calls if c[1] == 0xE5]) == 1
            session.pcie_mem_write(0x1000_0800, struct.pack("<Q", 0x40))
            armed_events.append(len(fake.control_calls))

        fake.xdata[ASM24_FENCE_XDATA_ADDR] = 0xAA
        session.sram_stream_write(ro_view, chunks, on_armed=_on_armed)
        ro_view.release()

        # Re-run a second transfer to prove async libusb_transfer & 512 KiB buffer reuse.
        second = _pattern_bytes(32768, seed=7)
        session.sram_stream_write(
            bytearray(second),
            plan_asm24_h2d_chunks(len(second)),
            on_armed=lambda: None,
        )

    assert len(armed_events) == 1
    assert fake.calls.count("libusb_alloc_transfer") == 2
    assert fake.calls.count("libusb_free_transfer") == 2
    if len(chunks) >= 2:
        assert fake.max_concurrent_in_flight == 2

    reconstructed = bytearray()
    for chunk in chunks:
        idx, wire, sentinel = fake.gpu_consumed_chunks[chunk.index]
        assert idx == chunk.index
        assert sentinel == chunk.sentinel
        assert len(wire) == chunk.wire_size
        reconstructed.extend(wire[: chunk.size])
    assert bytes(reconstructed) == payload


def test_sram_stream_write_300_chunks_wraps_u8_fence_and_handles_backpressure_and_eintr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _AsyncFakeLibusb()
    fake.interrupt_next_event_pump = True
    # Each chunk is 1 B so 300 chunks exercise > 256 u8 fence wraparound quickly.
    chunk_count = 300
    chunks = tuple(
        Asm24H2dChunk(
            index=i,
            offset=i,
            size=1,
            wire_size=ASM24_SRAM_SLOT_SIZE,
            sram_offset=((i & 1) + 1) * ASM24_SRAM_HALF_SIZE - ASM24_SRAM_SLOT_SIZE,
            sentinel_offset=((i & 1) + 1) * ASM24_SRAM_HALF_SIZE - 4,
            sentinel=asm24_sentinel(i),
        )
        for i in range(chunk_count)
    )
    payload = _pattern_bytes(chunk_count, seed=300)

    # Inject backpressure stalls where fence_u8 lags by 2 chunks across the 255->0 wrap boundary.
    # At chunk 2 (poll 3), fence=0 -> (2 - 0) & 0xFF == 2 (stall!).
    # At chunk 256 (poll 258), fence=254 -> (256 - 254) & 0xFF == 2 (stall across u8 wrap!).
    # At chunk 257 (poll 260), fence=255 -> (257 - 255) & 0xFF == 2 (stall across u8 wrap!).
    fake.stall_fence_at_poll = {
        3: 0,
        258: 254,
        260: 255,
    }

    with _open_session(monkeypatch, fake) as session:
        session.sram_stream_write(payload, chunks, on_armed=lambda: None)

    assert len(fake.gpu_consumed_chunks) == chunk_count
    delivered = bytes(wire[0] for _, wire, _ in fake.gpu_consumed_chunks)
    assert delivered == payload
    # 300 chunks + 3 backpressure re-polls = 303 XDATA 0xE4 reads.
    e4_reads = [c for c in fake.control_calls if c[1] == 0xE4]
    assert len(e4_reads) == chunk_count + 3


def test_sram_stream_write_reentrant_callback_during_control_transfer_and_stall_detection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # First verify clean completion when callbacks fire re-entrantly inside libusb_control_transfer.
    fake_ok = _AsyncFakeLibusb()
    fake_ok.reentrant_complete_on_control = True
    payload = _pattern_bytes(3 * ASM24_H2D_CHUNK_SIZE + 19, seed=123)
    chunks = plan_asm24_h2d_chunks(len(payload))

    with _open_session(monkeypatch, fake_ok) as session:
        session.sram_stream_write(payload, chunks, on_armed=lambda: None)

    reconstructed = b"".join(
        wire[: chunk.size]
        for chunk, (_, wire, _) in zip(chunks, fake_ok.gpu_consumed_chunks, strict=True)
    )
    assert reconstructed == payload

    # Now verify that if slot 0 fails re-entrantly with STALL during chunk 1's control transfer,
    # reap detects the failed status, cancels/reaps slot 1 without clear_halt, and frees exports.
    fake_stall = _AsyncFakeLibusb()
    fake_stall.reentrant_complete_on_control = True
    fake_stall.complete_status_at[1] = LibusbTransferStatus.STALL
    mutable_src = bytearray(payload)

    with _open_session(monkeypatch, fake_stall) as session:
        with pytest.raises(DeviceDisconnectedError) as exc_info:
            session.sram_stream_write(mutable_src, chunks, on_armed=lambda: None)
        assert exc_info.value.code == LibusbErrorCode.PIPE
        assert not fake_stall.in_flight
        assert fake_stall.clear_halt_endpoints == []
        # Zero leaked Py_buffer exports even while exc_info is live in scope.
        mutable_src.append(0xFF)
        mutable_src.pop()


@pytest.mark.parametrize(
    "failure_kind",
    [
        "submit_second_slot",
        "short_transfer",
        "fence_timeout",
        "reap_timeout",
        "disconnect_on_cancel",
        "alloc_second_transfer_oom",
    ],
)
def test_sram_stream_write_mid_flight_errors_cancel_reap_and_never_leak_buffers(
    monkeypatch: pytest.MonkeyPatch,
    failure_kind: str,
) -> None:
    fake = _AsyncFakeLibusb()
    payload = bytearray(_pattern_bytes(2 * ASM24_H2D_CHUNK_SIZE + 1024, seed=55))
    chunks = plan_asm24_h2d_chunks(len(payload))
    timeout_ms = 5000

    clock = [100.0]

    def _fake_monotonic() -> float:
        clock[0] += 0.02
        return clock[0]

    if failure_kind == "submit_second_slot":
        fake.fail_submit_at = 2
        fake.submit_error_code = LibusbErrorCode.PIPE
        expected_exc: type[Exception] = DeviceDisconnectedError
    elif failure_kind == "short_transfer":
        fake.short_transfer_at.add(1)
        expected_exc = UsbBulkTransferError
    elif failure_kind == "fence_timeout":
        monkeypatch.setattr("chestnut_pci.usb_session.time.monotonic", _fake_monotonic)
        for poll_idx in range(1, 50):
            fake.stall_fence_at_poll[poll_idx] = 0
        timeout_ms = 30
        expected_exc = LibUsbError
    elif failure_kind == "reap_timeout":
        monkeypatch.setattr("chestnut_pci.usb_session.time.monotonic", _fake_monotonic)
        fake.never_complete_submissions.add(1)
        timeout_ms = 30
        expected_exc = LibUsbError
    elif failure_kind == "disconnect_on_cancel":
        fake.fail_submit_at = 2
        fake.submit_error_code = LibusbErrorCode.NO_DEVICE
        fake.disconnect_on_cancel = True
        expected_exc = DeviceDisconnectedError
    else:
        assert failure_kind == "alloc_second_transfer_oom"
        fake.fail_alloc_at = 2
        expected_exc = LibUsbError

    with _open_session(monkeypatch, fake) as session:
        with pytest.raises(expected_exc) as exc_info:
            session.sram_stream_write(
                payload,
                chunks,
                on_armed=lambda: None,
                timeout_ms=timeout_ms,
            )
        assert exc_info.value is not None
        assert not fake.in_flight
        if failure_kind in ("submit_second_slot", "disconnect_on_cancel"):
            assert fake.clear_halt_endpoints == []
        # Buffer must have 0 active exports immediately while exc_info is still alive.
        payload.append(0x55)
        payload.clear()

    if failure_kind == "alloc_second_transfer_oom":
        assert isinstance(exc_info.value, LibUsbError)
        assert exc_info.value.code == LibusbErrorCode.NO_MEM
        assert fake.calls.count("libusb_alloc_transfer") == 2
        assert fake.calls.count("libusb_free_transfer") == 1
        assert not fake._allocated_transfers
    else:
        assert not fake._allocated_transfers


@pytest.mark.parametrize(
    "payload_size",
    [
        0,
        1,
        512,
        16383,
        16384,
        16385,
        ASM24_H2D_CHUNK_SIZE - 1,
        ASM24_H2D_CHUNK_SIZE,
        ASM24_H2D_CHUNK_SIZE + 1,
        ASM24_D2H_CHUNK_SIZE - 1,
        ASM24_D2H_CHUNK_SIZE,
        ASM24_D2H_CHUNK_SIZE + 123,
    ],
)
def test_sram_stream_read_into_dual_half_skips_sentinel_gap_and_unpacks_exact_bytes(
    monkeypatch: pytest.MonkeyPatch,
    payload_size: int,
) -> None:
    fake = _AsyncFakeLibusb()
    expected = _pattern_bytes(payload_size, seed=payload_size + 4096)
    chunks = plan_asm24_d2h_chunks(payload_size)
    released_indices: list[int] = []

    def _populate_sram_for_d2h(seq: int, sram: bytearray) -> None:
        chunk = chunks[seq - 1]
        # Poison both 512-byte sentinel guard sectors [0x3FE00..0x40000) and [0x7FE00..0x80000)
        # with fake sentinels 0x51000000 | k so any off-by-one unpack immediately corrupts output.
        poison = struct.pack("<I", 0x5100DEAD) * (ASM24_SRAM_SECTOR_SIZE // 4)
        sram[ASM24_H2D_CHUNK_SIZE:ASM24_SRAM_HALF_SIZE] = poison
        sram[ASM24_SRAM_SIZE - ASM24_SRAM_SECTOR_SIZE : ASM24_SRAM_SIZE] = poison

        sram[0 : chunk.first_size] = expected[chunk.offset : chunk.offset + chunk.first_size]
        if chunk.second_size > 0:
            src_off = chunk.offset + ASM24_H2D_CHUNK_SIZE
            sram[ASM24_SRAM_HALF_SIZE : ASM24_SRAM_HALF_SIZE + chunk.second_size] = expected[
                src_off : src_off + chunk.second_size
            ]

    fake.on_gpu_ready_for_d2h = _populate_sram_for_d2h
    dest = bytearray(payload_size)

    with _open_session(monkeypatch, fake) as session:
        fake.xdata[ASM24_FENCE_XDATA_ADDR] = 0x77

        def _on_armed() -> None:
            assert fake.xdata[ASM24_FENCE_XDATA_ADDR] == 0
            session.pcie_mem_write(0x1000_0800, struct.pack("<Q", 0x80))

        def _release_chunk(next_seq: int) -> None:
            # Verify 0xF2 | 0x8000 was already armed BEFORE usb_go is poked!
            assert len(fake.armed_in) == 1
            released_indices.append(next_seq)
            session.pcie_mem_write(0x2000_0020, struct.pack("<I", next_seq))
            assert fake.on_gpu_ready_for_d2h is not None
            fake.on_gpu_ready_for_d2h(next_seq, fake.sram)

        n = session.sram_stream_read_into(
            dest,
            chunks,
            on_armed=_on_armed,
            release_chunk=_release_chunk,
        )

    assert n == payload_size
    assert bytes(dest) == expected
    assert released_indices == [c.index + 1 for c in chunks]
    f2_reads = [c for c in fake.control_calls if c[1] == 0xF2]
    assert len(f2_reads) == len(chunks)
    for call, chunk in zip(f2_reads, chunks, strict=True):
        assert call[2] == (chunk.wire_size // ASM24_SRAM_SECTOR_SIZE) | 0x8000
        assert call[3] == chunk.slot_count << 8


def test_sram_stream_typed_views_validation_and_d2h_error_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _AsyncFakeLibusb()
    raw_bytes = _pattern_bytes(64, seed=11)
    src_backing = bytearray(raw_bytes)
    u32_src = memoryview(src_backing).cast("I")

    with _open_session(monkeypatch, fake) as session:
        # Typed uint32 view (len == 16, nbytes == 64) works cleanly via _open_byte_view.
        session.sram_stream_write(u32_src, plan_asm24_h2d_chunks(64), on_armed=lambda: None)
        u32_src.release()
        assert fake.gpu_consumed_chunks[0][1][:64] == raw_bytes

        # Empty stream write/read are clean no-ops when chunks == () and nbytes == 0.
        before_calls = len(fake.control_calls)
        session.sram_stream_write(b"", (), on_armed=lambda: (_ for _ in ()).throw(AssertionError()))
        assert (
            session.sram_stream_read_into(
                bytearray(),
                (),
                on_armed=lambda: (_ for _ in ()).throw(AssertionError()),
                release_chunk=lambda _: None,
            )
            == 0
        )
        assert len(fake.control_calls) == before_calls

        # Validation failures reject before touching USB.
        with pytest.raises(PciMemoryError):
            session.sram_stream_write(b"1234", (), on_armed=lambda: None)
        with pytest.raises(PciMemoryError):
            session.sram_stream_read_into(
                bytearray(4),
                (),
                on_armed=lambda: None,
                release_chunk=lambda _: None,
            )
        with pytest.raises(PciMemoryError):
            session.sram_stream_write(
                b"1234",
                plan_asm24_h2d_chunks(8),
                on_armed=lambda: None,
            )
        with pytest.raises(TypeError, match="writable"):
            session.sram_stream_read_into(
                memoryview(b"1234"),
                plan_asm24_d2h_chunks(4),
                on_armed=lambda: None,
                release_chunk=lambda _: None,
            )
        with pytest.raises(ValueError, match="timeout_ms"):
            session.sram_stream_write(
                b"1234",
                plan_asm24_h2d_chunks(4),
                on_armed=lambda: None,
                timeout_ms=0,
            )
        with pytest.raises(ValueError, match="timeout_ms"):
            session.sram_stream_read_into(
                bytearray(4),
                plan_asm24_d2h_chunks(4),
                on_armed=lambda: None,
                release_chunk=lambda _: None,
                timeout_ms=-5,
            )
        with pytest.raises(ValueError, match="timeout_ms"):
            session.sram_stream_write(
                b"1234",
                plan_asm24_h2d_chunks(4),
                on_armed=lambda: None,
                timeout_ms=0x1_0000_0000,
            )

        # Non-disconnect bulk IN timeout clears halt on 0x81 and leaves session connected.
        fake.fail_bulk_in_code = LibusbErrorCode.TIMEOUT
        with pytest.raises(LibUsbError) as timeout_info:
            session.sram_stream_read_into(
                bytearray(64),
                plan_asm24_d2h_chunks(64),
                on_armed=lambda: None,
                release_chunk=lambda _: None,
            )
        assert timeout_info.value.code == LibusbErrorCode.TIMEOUT
        assert fake.clear_halt_endpoints == [_BULK_IN]
        fake.clear_halt_endpoints.clear()

        # Bulk IN pipe/disconnect latches DeviceDisconnectedError without clear_halt.
        fake.fail_bulk_in_code = LibusbErrorCode.PIPE
        u16_backing = bytearray(64)
        u16_dest = memoryview(u16_backing).cast("H")
        with pytest.raises(DeviceDisconnectedError) as exc_info:
            session.sram_stream_read_into(
                u16_dest,
                plan_asm24_d2h_chunks(64),
                on_armed=lambda: None,
                release_chunk=lambda _: None,
            )
        assert exc_info.value.code == LibusbErrorCode.PIPE
        assert fake.clear_halt_endpoints == []
        u16_dest.release()
        u16_backing.append(0xAA)
        u16_backing.clear()


def test_unretired_cancelled_urb_poisons_session_and_retains_stage_across_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _AsyncFakeLibusb()
    fake.never_complete_submissions.add(1)
    fake.ignore_cancel = True
    payload = _pattern_bytes(2 * ASM24_H2D_CHUNK_SIZE + 512, seed=91)
    chunks = plan_asm24_h2d_chunks(len(payload))
    clock = [200.0]

    def _fast_clock() -> float:
        clock[0] += 0.25
        return clock[0]

    monkeypatch.setattr("chestnut_pci.usb_session.time.monotonic", _fast_clock)
    session = _open_session(monkeypatch, fake)
    with pytest.raises(LibUsbError):
        session.sram_stream_write(payload, chunks, on_armed=lambda: None, timeout_ms=50)

    assert len(fake.in_flight) == 1
    with pytest.raises(PciMemoryError, match="poisoned"):
        session.sram_stream_write(b"1234", plan_asm24_h2d_chunks(4), on_armed=lambda: None)
    with pytest.raises(PciMemoryError, match="poisoned"):
        session.pcie_mem_read(0x1000, 4)

    session.close()
    assert "libusb_free_transfer" not in fake.calls
    assert "libusb_close" not in fake.calls
    assert "libusb_exit" not in fake.calls
    assert session._sram_stage_buf is not None
    assert session._c_callback is not None


def test_pcie_poke_u32_uses_0xf0_mode0_control_pipe_without_touching_bulk_dma(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _AsyncFakeLibusb()
    with _open_session(monkeypatch, fake) as session:
        fake.control_calls.clear()
        fake.calls.clear()

        # < 4 GiB address (e.g. BAR5 0x1000_3EC4) uses 3DW MWr fmt_type 0x40.
        session.pcie_poke_u32(0x1000_3EC4, 0)
        # >= 4 GiB address (e.g. BAR0 0x8_0030_0020) uses 4DW MWr fmt_type 0x60.
        session.pcie_poke_u32(0x8_0030_0020, 0x1234_5678)

        assert "libusb_bulk_transfer" not in fake.calls
        assert fake.control_calls == [
            (0x40, 0xF0, 0x0F40, 0, struct.pack("<III", 0x1000_3EC4, 0, 0), 5000),
            (0x40, 0xF0, 0x0F60, 0, struct.pack("<III", 0x0030_0020, 0x8, 0x1234_5678), 5000),
        ]

        with pytest.raises(PciMemoryError, match="4-byte aligned"):
            session.pcie_poke_u32(0x1002, 0)
        for bad_val in (True, -1, 0x1_0000_0000):
            with pytest.raises(ValueError, match="unsigned 32-bit"):
                session.pcie_poke_u32(0x1000, bad_val)


def _memory_headers(fake: _AsyncFakeLibusb) -> list[tuple[int, int, int, int, int]]:
    # (format_type, mode, address_low, address_high, dword_count) of each streamed 0xF0 header.
    headers = []
    for request_type, request, value, index, payload, _timeout in fake.control_calls:
        if request_type == _CONTROL_OUT and request == 0xF0 and index != 0:
            assert value >> 8 == 0x0F
            low, high, dwords = struct.unpack("<III", payload)
            headers.append((value & 0xFF, index, low, high, dwords))
    return headers


def test_streamed_read_below_4_gib_uses_32bit_read_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _AsyncFakeLibusb()
    with _open_session(monkeypatch, fake) as session:
        fake.control_calls.clear()
        assert session.pcie_mem_read(0x1000_0000, 16) == bytes(16)
        assert _memory_headers(fake) == [(0x00, _MEMORY_READ_MODE, 0x1000_0000, 0, 4)]


def test_streamed_write_below_4_gib_uses_32bit_write_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _AsyncFakeLibusb()
    with _open_session(monkeypatch, fake) as session:
        fake.control_calls.clear()
        session.pcie_mem_write(0x1000_0000, bytes(16))
        assert _memory_headers(fake) == [(0x40, _MEMORY_WRITE_MODE, 0x1000_0000, 0, 4)]


def test_streamed_read_and_write_at_or_above_4_gib_keep_64bit_formats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _AsyncFakeLibusb()
    with _open_session(monkeypatch, fake) as session:
        fake.control_calls.clear()
        session.pcie_mem_read(0x8_0030_0000, 16)
        session.pcie_mem_write(0x8_0030_0000, bytes(16))
        assert [call[2:5] for call in fake.control_calls] == [
            (0x0F20, _MEMORY_READ_MODE, struct.pack("<III", 0x0030_0000, 0x8, 4)),
            (0x0F60, _MEMORY_WRITE_MODE, struct.pack("<III", 0x0030_0000, 0x8, 4)),
        ]


def test_streamed_multi_chunk_transfers_below_4_gib_use_32bit_format_for_every_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _AsyncFakeLibusb()
    size = 2 * _MEMORY_CHUNK + 8
    base = 0x2000_0000
    with _open_session(monkeypatch, fake) as session:
        fake.control_calls.clear()
        session.pcie_mem_read(base, size)
        session.pcie_mem_write(base, bytes(size))
        chunks = [(0, _MEMORY_CHUNK), (_MEMORY_CHUNK, _MEMORY_CHUNK), (2 * _MEMORY_CHUNK, 8)]
        assert _memory_headers(fake) == [
            *((0x00, _MEMORY_READ_MODE, base + off, 0, n // 4) for off, n in chunks),
            *((0x40, _MEMORY_WRITE_MODE, base + off, 0, n // 4) for off, n in chunks),
        ]


def test_streamed_transfers_at_the_4_gib_boundary_pick_format_by_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _AsyncFakeLibusb()
    with _open_session(monkeypatch, fake) as session:
        fake.control_calls.clear()
        session.pcie_mem_read(_FOUR_GIB - 16, 16)
        session.pcie_mem_write(_FOUR_GIB - 16, bytes(16))
        session.pcie_mem_read(_FOUR_GIB, 16)
        session.pcie_mem_write(_FOUR_GIB, bytes(16))
        assert _memory_headers(fake) == [
            (0x00, _MEMORY_READ_MODE, _FOUR_GIB - 16, 0, 4),
            (0x40, _MEMORY_WRITE_MODE, _FOUR_GIB - 16, 0, 4),
            (0x20, _MEMORY_READ_MODE, 0, 1, 4),
            (0x60, _MEMORY_WRITE_MODE, 0, 1, 4),
        ]


def test_streamed_transfers_crossing_4_gib_raise_without_sending_a_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _AsyncFakeLibusb()
    with _open_session(monkeypatch, fake) as session:
        fake.control_calls.clear()
        fake.calls.clear()
        match = "0xFFFFFFF8 with size 16 crosses 4 GiB"
        with pytest.raises(PciMemoryError, match=match):
            session.pcie_mem_read(_FOUR_GIB - 8, 16)
        with pytest.raises(PciMemoryError, match=match):
            session.pcie_mem_read_into(_FOUR_GIB - 8, bytearray(16))
        with pytest.raises(PciMemoryError, match=match):
            session.pcie_mem_write(_FOUR_GIB - 8, bytes(16))
        assert fake.control_calls == []
        assert "libusb_bulk_transfer" not in fake.calls
