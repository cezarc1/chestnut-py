import ctypes
import struct
from collections import deque
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, cast

from chestnut_pci import (
    ASM24_SRAM_SECTOR_SIZE,
    ASM24_SRAM_SIZE,
    ASM24_SRAM_SLOT_SIZE,
    UsbDeviceInfo,
    UsbSession,
)
from chestnut_pci.usb import (
    LibusbErrorCode,
    _ContextPointer,
    _DeviceListPointer,
    _DevicePointer,
    _HandlePointer,
    _LibusbContext,
    _LibusbDevice,
    _LibusbDeviceHandle,
)

if TYPE_CHECKING:
    from ctypes import _CArgObject, _Pointer

    from chestnut_pci.usb import _LibusbApi

CONTROL_OUT = 0x40
CONTROL_IN = 0xC0
XDATA_READ = 0xE4
PCIE_REQUEST = 0xF0
SRAM_ARM = 0xF2
BULK_OUT = 0x02
BULK_IN = 0x81
REQUEST_STATUS_XDATA = 0xB296
LTSSM_XDATA = 0xB450
LTSSM_LINK_UP = 0x78
_STATUS_ERROR = 0x01
_STATUS_COMPLETE = 0x02
_NO_COMPLETION = 0xFF
_READ_DIRECTION = 0x8000
_MEMORY_READ_FORMATS = (0x00, 0x20)
_MEMORY_WRITE_FORMATS = (0x40, 0x60)
_CONFIG_READ_FORMATS = (0x04, 0x05)

_DEVICE = UsbDeviceInfo(
    vendor_id=0xADD1,
    product_id=0x0001,
    bus_number=2,
    device_address=7,
    product="Chestnut fake dock",
)


class RequestState(StrEnum):
    IDLE = "idle"
    PENDING = "pending"
    COMPLETE = "complete"
    ERROR = "error"


@dataclass(slots=True)
class SramArm:
    offset: int
    remaining: int


@dataclass(frozen=True, slots=True)
class CardRequest:
    format_type: int
    address: int


class FakeDockLibusb:
    """A small model of the dock's memory and its single-request engine, at the libusb surface.

    * ``0xF2`` OUT arms dock memory. Write arms queue; a bulk OUT fills the oldest first.
    * A read arm is collected by bulk IN only after ``card_writes_trigger`` (the card's write of
      the dock's trigger address); before that the bulk IN times out.
    * ``0xF0`` OUT starts one request to the card. While ``held`` (a card read of an armed slot
      that has no data yet), the request stays pending: the status register shows nothing and a
      collect (``0xF0`` IN) returns status 0xFF. ``release_hold`` (or, by default, any fill)
      lets the pending request complete.
    """

    def __init__(self) -> None:
        self.sram = bytearray(ASM24_SRAM_SIZE)
        self.write_arms: deque[SramArm] = deque()
        self.read_arm: SramArm | None = None
        self.trigger_written = False
        self.read_needs_trigger = True
        self.events: list[str] = []
        self.requests: list[CardRequest] = []
        self.memory: dict[int, int] = {}
        self.config: dict[int, int] = {}
        self.held = False
        self.release_hold_on_fill = True
        self.state = RequestState.IDLE
        self.fail_next_request = False
        self.completion_status = 0
        self.status_polls = 0
        self.collects = 0
        self.fail_bulk_in = False
        self.cleared_halts: list[int] = []
        self.bulk_out_addresses: list[int] = []
        self._reply = 0

    def open_session(self) -> UsbSession:
        device_list = (_DevicePointer * 1)(_DevicePointer(_LibusbDevice()))
        return UsbSession(
            _DEVICE,
            cast("_LibusbApi", self),
            _ContextPointer(_LibusbContext()),
            ctypes.cast(device_list, _DeviceListPointer),
            _HandlePointer(_LibusbDeviceHandle()),
        )

    def hold(self) -> None:
        self.held = True
        self.events.append("hold")

    def release_hold(self) -> None:
        self.held = False
        self.events.append("release hold")
        if self.state is RequestState.PENDING:
            self.state = RequestState.COMPLETE

    def card_writes_trigger(self) -> None:
        self.trigger_written = True
        self.events.append("trigger")

    @property
    def armed_write_bytes(self) -> int:
        return sum(arm.remaining for arm in self.write_arms)

    def _arm(self, value: int, index: int) -> None:
        sectors = value & 0x7FFF
        slot_start = index & 0xFF
        slots = (index >> 8) or 1
        offset = slot_start * ASM24_SRAM_SLOT_SIZE
        size = sectors * ASM24_SRAM_SECTOR_SIZE
        assert size <= slots * ASM24_SRAM_SLOT_SIZE, "more sectors than the armed slots hold"
        assert offset + size <= ASM24_SRAM_SIZE, "arm past the end of the dock's memory"
        if value & _READ_DIRECTION:
            assert not self.write_arms, "read armed while write arms are outstanding"
            self.read_arm = SramArm(offset, size)
            self.events.append(f"arm read {slot_start}+{slots}")
        else:
            self.write_arms.append(SramArm(offset, size))
            self.events.append(f"arm write {slot_start}+{slots}")

    def _start_request(self, value: int, index: int, payload: bytes) -> None:
        assert index & 0x3 == 0, "only single requests (mode 0) are modelled"
        format_type = value & 0xFF
        address_low, address_high, _ = struct.unpack("<III", payload)
        address = (address_high << 32) | address_low
        self.requests.append(CardRequest(format_type, address))
        self.events.append(f"request 0x{address:X}")
        if format_type in _MEMORY_WRITE_FORMATS:
            self.memory[address] = struct.unpack_from("<I", payload, 8)[0]
            self._reply = 0
        elif format_type in _MEMORY_READ_FORMATS:
            self._reply = self.memory.get(address, 0)
        elif format_type in _CONFIG_READ_FORMATS:
            self._reply = self.config.get(address, 0)
        else:
            self._reply = 0
        if self.fail_next_request:
            self.fail_next_request = False
            self.state = RequestState.ERROR
        elif self.held:
            self.state = RequestState.PENDING
        else:
            self.state = RequestState.COMPLETE

    def _collect(self) -> bytes:
        self.collects += 1
        state = self.state
        if state is RequestState.COMPLETE:
            self.state = RequestState.IDLE
            self.events.append("collect")
            return struct.pack("<IBBBB", self._reply, self.completion_status << 5, 0, 0, 0)
        if state is RequestState.ERROR:
            self.state = RequestState.IDLE
            return struct.pack("<IBBBB", 0, 0, 0, 0, _STATUS_ERROR)
        return struct.pack("<IBBBB", 0, 0, 0, 0, _NO_COMPLETION)

    def _xdata(self, address: int) -> int:
        if address == REQUEST_STATUS_XDATA:
            self.status_polls += 1
            if self.state is RequestState.COMPLETE:
                return _STATUS_COMPLETE
            if self.state is RequestState.ERROR:
                return _STATUS_ERROR
            return 0
        if address == LTSSM_XDATA:
            return LTSSM_LINK_UP
        return 0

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
        assert timeout > 0
        payload = bytes(data[:length])
        if request_type == CONTROL_OUT and request == SRAM_ARM:
            self._arm(value, index)
        elif request_type == CONTROL_OUT and request == PCIE_REQUEST:
            self._start_request(value, index, payload)
        elif request_type == CONTROL_IN and request == PCIE_REQUEST:
            reply = self._collect()
            assert length == len(reply)
            ctypes.memmove(data, reply, length)
        elif request_type == CONTROL_IN and request == XDATA_READ:
            for offset in range(length):
                data[offset] = self._xdata(value + offset)
        else:
            msg = (
                f"the fake dock does not model request 0x{request:02X} (type 0x{request_type:02X})"
            )
            raise AssertionError(msg)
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
        assert timeout > 0
        moved = ctypes.cast(transferred, ctypes.POINTER(ctypes.c_int))
        if endpoint == BULK_OUT:
            self.bulk_out_addresses.append(ctypes.addressof(data))
            done = self._fill(bytes(data[:length]))
            moved.contents.value = done
            return 0 if done == length else LibusbErrorCode.TIMEOUT
        assert endpoint == BULK_IN
        arm = self.read_arm
        if (
            self.fail_bulk_in
            or arm is None
            or (self.read_needs_trigger and not self.trigger_written)
        ):
            moved.contents.value = 0
            self.events.append("bulk in timed out")
            return LibusbErrorCode.TIMEOUT
        size = min(length, arm.remaining)
        ctypes.memmove(data, bytes(self.sram[arm.offset : arm.offset + size]), size)
        self.read_arm = None
        self.trigger_written = False
        self.events.append(f"bulk in {size}")
        moved.contents.value = size
        return 0

    def _fill(self, payload: bytes) -> int:
        done = 0
        while done < len(payload) and self.write_arms:
            arm = self.write_arms[0]
            take = min(len(payload) - done, arm.remaining)
            self.sram[arm.offset : arm.offset + take] = payload[done : done + take]
            arm.offset += take
            arm.remaining -= take
            done += take
            if arm.remaining == 0:
                self.write_arms.popleft()
        self.events.append(f"fill {done}")
        if done and self.held and self.release_hold_on_fill:
            self.release_hold()
        return done

    def libusb_clear_halt(self, handle: "_Pointer[_LibusbDeviceHandle]", endpoint: int) -> int:
        assert handle
        self.cleared_halts.append(endpoint)
        return 0

    def libusb_release_interface(
        self, handle: "_Pointer[_LibusbDeviceHandle]", interface_number: int
    ) -> int:
        assert handle
        assert interface_number == 0
        return 0

    def libusb_close(self, handle: "_Pointer[_LibusbDeviceHandle]") -> None:
        assert handle

    def libusb_free_device_list(
        self, devices: "_Pointer[_Pointer[_LibusbDevice]]", unref_devices: int
    ) -> None:
        assert devices
        assert unref_devices == 1

    def libusb_exit(self, context: "_Pointer[_LibusbContext]") -> None:
        assert context
