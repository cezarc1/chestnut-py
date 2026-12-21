import ast
import ctypes
import struct
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from typing_extensions import override

if TYPE_CHECKING:
    from ctypes import _CArgObject, _Pointer

from chestnut_pci import errors as pci_errors
from chestnut_pci import usb as pci_usb
from chestnut_pci import usb_session as pci_usb_session
from chestnut_pci.errors import (
    ChestnutError,
    DeviceDisconnectedError,
    LibUsbError,
    UsbTransferError,
)
from chestnut_pci.usb import (
    LibusbErrorCode,
    LibusbTransferStatus,
    UsbDeviceInfo,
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
from chestnut_pci.usb_session import (
    ASM24_FENCE_XDATA_ADDR,
    ASM24_SRAM_SECTOR_SIZE,
    ASM24_SRAM_SIZE,
    ASM24_SRAM_SLOT_SIZE,
    Asm24H2dChunk,
    UsbSession,
    UsbSessionClosedError,
    open_usb_session,
    plan_asm24_d2h_chunks,
    plan_asm24_h2d_chunks,
)

_DEVICE = UsbDeviceInfo(
    vendor_id=0xADD1,
    product_id=0x0001,
    bus_number=2,
    device_address=7,
    product="Chestnut ASM2464PD",
)


class _DisconnectFakeLibusb:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.control_calls: list[tuple[int, int, int, int, int]] = []
        self.bulk_calls: list[tuple[int, int]] = []
        self.clear_halt_endpoints: list[int] = []
        self.release_code = 0
        self.control_error_code: int | None = None
        self.bulk_error_code: int | None = None
        self.slot0_completion_status: int = LibusbTransferStatus.COMPLETED

        self._context = _ContextPointer(_LibusbContext())
        self._device = _DevicePointer(_LibusbDevice())
        self._device_list = (_DevicePointer * 2)(self._device)
        self._handle_obj = _LibusbDeviceHandle()
        self._allocated: dict[int, _LibusbTransfer] = {}
        self.in_flight: list[_Pointer[_LibusbTransfer]] = []
        self._cancelled_addrs: set[int] = set()
        self._submit_count = 0
        self.xdata = bytearray(0x10000)
        self.sram = bytearray(ASM24_SRAM_SIZE)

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
        assert not self.in_flight, "closed handle with in-flight async transfer"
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
        return self.release_code

    def libusb_set_interface_alt_setting(
        self,
        handle: "_Pointer[_LibusbDeviceHandle]",
        interface_number: int,
        alternate_setting: int,
    ) -> int:
        assert bool(handle)
        assert (interface_number, alternate_setting) == (0, 0)
        return 0

    def libusb_clear_halt(
        self,
        handle: "_Pointer[_LibusbDeviceHandle]",
        endpoint: int,
    ) -> int:
        assert bool(handle)
        self.calls.append("libusb_clear_halt")
        self.clear_halt_endpoints.append(endpoint)
        return 0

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
        assert timeout > 0
        self.calls.append("libusb_control_transfer")
        self.control_calls.append((request_type, request, value, index, length))
        if self.control_error_code is not None:
            return self.control_error_code
        if request_type == 0xC0 and request == 0xE4:
            ctypes.memmove(data, bytes(self.xdata[value : value + length]), length)
            return length
        if request_type == 0x40 and request == 0xE5:
            self.xdata[value] = index & 0xFF
            return 0
        if request_type == 0x40 and request == 0xF2:
            return 0
        if request == 0xF0:
            if request_type == 0xC0:
                ctypes.memmove(data, struct.pack("<I4B", 0x12345678, 0, 0, 0, 0), length)
            return length
        return length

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
        assert len(data) >= length
        assert timeout > 0
        self.calls.append("libusb_bulk_transfer")
        self.bulk_calls.append((endpoint, length))
        if self.bulk_error_code is not None:
            return self.bulk_error_code
        out = ctypes.cast(transferred, ctypes.POINTER(ctypes.c_int))
        out[0] = length
        return 0

    def libusb_alloc_transfer(self, iso_packets: int) -> "_Pointer[_LibusbTransfer]":
        assert iso_packets == 0
        self.calls.append("libusb_alloc_transfer")
        xfer = _LibusbTransfer()
        self._allocated[ctypes.addressof(xfer)] = xfer
        return ctypes.pointer(xfer)

    def libusb_free_transfer(self, transfer: "_Pointer[_LibusbTransfer]") -> None:
        assert bool(transfer)
        addr = ctypes.addressof(transfer.contents)
        assert all(ctypes.addressof(active.contents) != addr for active in self.in_flight)
        self.calls.append("libusb_free_transfer")
        del self._allocated[addr]

    def libusb_submit_transfer(self, transfer: "_Pointer[_LibusbTransfer]") -> int:
        assert bool(transfer)
        self.calls.append("libusb_submit_transfer")
        self._submit_count += 1
        self.in_flight.append(transfer)
        # Advance fence after first slot submission so slot 1 can also be submitted in flight.
        if self._submit_count == 1:
            self.xdata[ASM24_FENCE_XDATA_ADDR] = 1
        return 0

    def libusb_cancel_transfer(self, transfer: "_Pointer[_LibusbTransfer]") -> int:
        assert bool(transfer)
        self.calls.append("libusb_cancel_transfer")
        addr = ctypes.addressof(transfer.contents)
        for active in self.in_flight:
            if ctypes.addressof(active.contents) == addr:
                self._cancelled_addrs.add(addr)
                return 0
        return LibusbErrorCode.NOT_FOUND

    def libusb_handle_events_timeout_completed(
        self,
        context: "_Pointer[_LibusbContext]",
        tv: "_CArgObject",
        completed: "_CArgObject",
    ) -> int:
        assert bool(context)
        tv_ptr = ctypes.cast(tv, ctypes.POINTER(_Timeval))
        assert tv_ptr.contents.tv_sec >= 0
        self.calls.append("libusb_handle_events_timeout_completed")
        comp_ptr = ctypes.cast(completed, ctypes.POINTER(ctypes.c_int))
        if comp_ptr.contents.value != 0 or not self.in_flight:
            return 0
        xfer_ptr = self.in_flight.pop(0)
        xfer = xfer_ptr.contents
        addr = ctypes.addressof(xfer)
        if addr in self._cancelled_addrs:
            self._cancelled_addrs.discard(addr)
            xfer.status = LibusbTransferStatus.CANCELLED
            xfer.actual_length = 0
        else:
            xfer.status = self.slot0_completion_status
            xfer.actual_length = xfer.length if xfer.status == LibusbTransferStatus.COMPLETED else 0
        xfer.callback(xfer_ptr)
        return 0


def _open_fake_session(
    monkeypatch: pytest.MonkeyPatch,
    fake: _DisconnectFakeLibusb,
) -> UsbSession:
    monkeypatch.setattr("chestnut_pci.usb_session._load_libusb", lambda: fake)
    return open_usb_session(_DEVICE)


def test_errors_module_has_zero_imports_and_diamond_hierarchy() -> None:
    errors_path = Path(pci_errors.__file__)
    tree = ast.parse(errors_path.read_text(encoding="utf-8"), filename=str(errors_path))
    import_nodes = [
        node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    assert import_nodes == []

    assert issubclass(LibUsbError, ChestnutError)
    assert issubclass(UsbTransferError, ChestnutError)
    assert issubclass(DeviceDisconnectedError, UsbTransferError)
    assert issubclass(DeviceDisconnectedError, LibUsbError)
    assert issubclass(DeviceDisconnectedError, ChestnutError)

    assert pci_usb.LibUsbError is LibUsbError
    assert pci_usb.DeviceDisconnectedError is DeviceDisconnectedError
    assert pci_usb_session.UsbTransferError is UsbTransferError
    assert pci_usb_session.DeviceDisconnectedError is DeviceDisconnectedError

    libusb_err = LibUsbError("libusb_open", -6)
    assert (libusb_err.operation, libusb_err.code) == ("libusb_open", -6)
    assert str(libusb_err) == "libusb_open failed with libusb error code -6"

    xfer_err = UsbTransferError(0xE4, 8, 2)
    assert (xfer_err.request, xfer_err.expected, xfer_err.actual) == (0xE4, 8, 2)
    assert str(xfer_err) == "USB control request 0xE4 transferred 2 bytes; expected 8"

    disc_err = DeviceDisconnectedError("libusb_control_transfer", -4)
    assert disc_err.operation == "libusb_control_transfer"
    assert disc_err.code == -4
    assert disc_err.request == -1
    assert disc_err.expected == 0
    assert disc_err.actual == 0
    assert (
        str(disc_err)
        == "Chestnut USB device disconnected during libusb_control_transfer (libusb error code -4)"
    )


def test_usb_device_info_stable_id_precedence_and_sanitization() -> None:
    with_clean_serial = UsbDeviceInfo(
        vendor_id=0xADD1,
        product_id=0x0001,
        bus_number=2,
        device_address=7,
        product="Chestnut",
        serial_number="1a2b3c4d",
        port_path=(1, 3, 2),
    )
    assert with_clean_serial.stable_id == "1a2b3c4d"

    with_dirty_serial = UsbDeviceInfo(
        vendor_id=0xADD1,
        product_id=0x0001,
        bus_number=2,
        device_address=7,
        product="Chestnut",
        serial_number="  --SN/12:34..a_b-c-- \n",
        port_path=(1, 3, 2),
    )
    assert with_dirty_serial.stable_id == "SN-12-34..a_b-c"

    with_separator_only_serial = UsbDeviceInfo(
        vendor_id=0xADD1,
        product_id=0x0001,
        bus_number=2,
        device_address=7,
        product="Chestnut",
        serial_number=" ---/// ",
        port_path=(1, 3, 2),
    )
    assert with_separator_only_serial.stable_id == "usb-2-p1.3.2"

    with_port_path = UsbDeviceInfo(
        vendor_id=0xADD1,
        product_id=0x0001,
        bus_number=2,
        device_address=7,
        product="Chestnut",
        port_path=(1, 3, 2),
    )
    assert with_port_path.stable_id == "usb-2-p1.3.2"

    fallback = UsbDeviceInfo(
        vendor_id=0xADD1,
        product_id=0x0001,
        bus_number=2,
        device_address=7,
        product="Chestnut",
    )
    assert fallback.stable_id == "usb-2-7"
    assert fallback.location == "usb:2-7"


@pytest.mark.parametrize("error_code", [LibusbErrorCode.NO_DEVICE, LibusbErrorCode.PIPE])
@pytest.mark.parametrize("trigger", ["pcie_config_control", "pcie_mem_bulk"])
def test_pcie_request_and_bulk_disconnect_fail_fast_with_zero_retries_and_latch(
    monkeypatch: pytest.MonkeyPatch,
    error_code: int,
    trigger: str,
) -> None:
    fake = _DisconnectFakeLibusb()
    sleeps: list[float] = []
    monkeypatch.setattr("chestnut_pci.usb_session.time.sleep", sleeps.append)
    session = _open_fake_session(monkeypatch, fake)

    if trigger == "pcie_config_control":
        fake.control_error_code = error_code
        expected_op = "libusb_control_transfer"
        with pytest.raises(DeviceDisconnectedError) as caught:
            session.pci_config_read(0, 0, 0, 0)
        assert len(fake.control_calls) == 1
        assert sleeps == []
    else:
        fake.bulk_error_code = error_code
        expected_op = "libusb_bulk_transfer"
        with pytest.raises(DeviceDisconnectedError) as caught:
            session.pcie_mem_write(0x1000, b"\x01\x02\x03\x04")
        assert len(fake.bulk_calls) == 1

    assert (caught.value.operation, caught.value.code) == (expected_op, error_code)
    calls_after_latch = len(fake.calls)

    # Every subsequent operation raises DeviceDisconnectedError immediately with 0 libusb calls.
    for action in (
        session.verify_link,
        lambda: session.pci_config_read(0, 0, 0, 0),
        lambda: session.pci_config_write(0, 0, 0, 0, 0),
        lambda: session.pcie_poke_u32(0x1000, 0),
        lambda: session.pcie_mem_read(0x1000, 4),
        lambda: session.pcie_mem_write(0x1000, b"1234"),
        lambda: session.sram_write(b"1234"),
        lambda: session.sram_read(4),
        lambda: session.xdata_read(0xA800, 1),
        lambda: session.xdata_write(0xA800, b"\x01"),
        lambda: session.sram_stream_write(
            b"1234",
            plan_asm24_h2d_chunks(4),
            on_armed=lambda: None,
        ),
        lambda: session.sram_stream_read_into(
            bytearray(4),
            plan_asm24_d2h_chunks(4),
            on_armed=lambda: None,
            release_chunk=lambda _: None,
        ),
    ):
        with pytest.raises(DeviceDisconnectedError) as latched:
            action()
        assert (latched.value.operation, latched.value.code) == (expected_op, error_code)

    with pytest.raises(DeviceDisconnectedError), session:
        pass
    assert len(fake.calls) == calls_after_latch

    # close() suppresses release_interface failures once disconnected, and _closed takes precedence.
    fake.release_code = -6
    session.close()
    assert fake.calls[-3:] == ["libusb_close", "libusb_free_device_list", "libusb_exit"]
    with pytest.raises(UsbSessionClosedError):
        session.pci_config_read(0, 0, 0, 0)


def _second_h2d_chunk() -> Asm24H2dChunk:
    second = plan_asm24_h2d_chunks(ASM24_SRAM_SECTOR_SIZE, base_index=1)[0]
    return Asm24H2dChunk(
        index=1,
        offset=ASM24_SRAM_SECTOR_SIZE,
        size=second.size,
        wire_size=second.wire_size,
        sram_offset=second.sram_offset,
        sentinel_offset=second.sentinel_offset,
        sentinel=second.sentinel,
    )


@pytest.mark.parametrize(
    ("completion_status", "expected_code"),
    [
        (LibusbTransferStatus.NO_DEVICE, LibusbErrorCode.NO_DEVICE),
        (LibusbTransferStatus.STALL, LibusbErrorCode.PIPE),
    ],
)
def test_async_disconnect_and_stall_cancel_drain_in_flight_urb_without_clear_halt(
    monkeypatch: pytest.MonkeyPatch,
    completion_status: int,
    expected_code: int,
) -> None:
    fake = _DisconnectFakeLibusb()
    fake.slot0_completion_status = completion_status
    payload = b"\x5a" * (2 * ASM24_SRAM_SLOT_SIZE)
    chunks = (
        plan_asm24_h2d_chunks(ASM24_SRAM_SECTOR_SIZE, base_index=0)[0],
        _second_h2d_chunk(),
    )

    session = _open_fake_session(monkeypatch, fake)
    with pytest.raises(DeviceDisconnectedError) as caught:
        session.sram_stream_write(
            payload[: 2 * ASM24_SRAM_SECTOR_SIZE],
            chunks,
            on_armed=lambda: None,
        )

    assert caught.value.operation == "libusb_bulk_out_transfer"
    assert caught.value.code == expected_code
    # Slot 1 was in flight when slot 0 failed and must be cancelled and drained before buffer free.
    assert "libusb_cancel_transfer" in fake.calls
    assert not fake.in_flight
    assert fake.clear_halt_endpoints == []

    session.close()
    assert fake.calls.count("libusb_free_transfer") == 2
    assert "libusb_close" in fake.calls


@pytest.mark.parametrize(
    "benign_release_code",
    [LibusbErrorCode.NO_DEVICE, LibusbErrorCode.PIPE, LibusbErrorCode.NOT_FOUND],
)
def test_close_and_context_exit_suppress_disconnect_release_errors_and_never_mask_body_exception(
    monkeypatch: pytest.MonkeyPatch,
    benign_release_code: int,
) -> None:
    # 1. Healthy session suppresses (-4, -9, -5) from libusb_release_interface and finishes cleanup.
    fake_benign = _DisconnectFakeLibusb()
    fake_benign.release_code = benign_release_code
    session_benign = _open_fake_session(monkeypatch, fake_benign)
    session_benign.close()
    assert fake_benign.calls[-4:] == [
        "libusb_release_interface",
        "libusb_close",
        "libusb_free_device_list",
        "libusb_exit",
    ]

    # 2. Healthy session still raises non-disconnect LibUsbError (-6) on normal exit.
    fake_err = _DisconnectFakeLibusb()
    fake_err.release_code = -6
    session_err = _open_fake_session(monkeypatch, fake_err)
    with pytest.raises(LibUsbError) as release_exc, session_err:
        pass
    assert release_exc.value.code == -6
    assert fake_err.calls[-3:] == ["libusb_close", "libusb_free_device_list", "libusb_exit"]

    # 3. __exit__ never masks an in-flight body exception even if close() raises LibUsbError(-6).
    fake_body = _DisconnectFakeLibusb()
    fake_body.release_code = -6
    session_body = _open_fake_session(monkeypatch, fake_body)
    body_error = RuntimeError("original body failure")
    with pytest.raises(RuntimeError, match="original body failure"), session_body:
        raise body_error
    assert fake_body.calls[-3:] == ["libusb_close", "libusb_free_device_list", "libusb_exit"]


class _ContendedFakeLibusb(_DisconnectFakeLibusb):
    """Refuses to configure the device a number of times.

    macOS does this while another process that is only listing USB devices has it open.
    """

    def __init__(self, refusals: int, code: int = LibusbErrorCode.NO_DEVICE) -> None:
        super().__init__()
        self.refusals = refusals
        self.code = code

    @override
    def libusb_set_configuration(
        self,
        handle: "_Pointer[_LibusbDeviceHandle]",
        configuration: int,
    ) -> int:
        self.calls.append("libusb_set_configuration")
        if self.refusals:
            self.refusals -= 1
            return self.code
        return super().libusb_set_configuration(handle, configuration)


def _opening_calls(fake: _ContendedFakeLibusb) -> list[str]:
    wanted = {"libusb_open", "libusb_set_configuration", "libusb_close"}
    return [call.removeprefix("libusb_") for call in fake.calls if call in wanted]


def test_an_open_that_collides_with_another_process_listing_devices_is_tried_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("chestnut_pci.usb_session.time.sleep", sleeps.append)
    fake = _ContendedFakeLibusb(refusals=2)

    session = _open_fake_session(monkeypatch, fake)

    # Each refused handle is closed before the device is opened again.
    assert _opening_calls(fake) == [
        "open",
        "set_configuration",
        "close",
        "open",
        "set_configuration",
        "close",
        "open",
        "set_configuration",
    ]
    assert len(sleeps) == 2
    assert all(0.0 < seconds <= 0.05 for seconds in sleeps)
    session.close()
    assert _opening_calls(fake).count("close") == 3


def test_a_device_that_stays_unconfigurable_is_reported_after_a_bounded_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("chestnut_pci.usb_session.time.sleep", sleeps.append)
    fake = _ContendedFakeLibusb(refusals=10_000)

    with pytest.raises(LibUsbError) as caught:
        _open_fake_session(monkeypatch, fake)

    assert (caught.value.operation, caught.value.code) == (
        "libusb_set_configuration",
        LibusbErrorCode.NO_DEVICE,
    )
    opens = _opening_calls(fake).count("open")
    assert 2 <= opens <= 200
    assert _opening_calls(fake).count("close") == opens
    assert 0.1 <= sum(sleeps) <= 2.0


def test_any_other_refusal_to_configure_is_reported_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("chestnut_pci.usb_session.time.sleep", sleeps.append)
    fake = _ContendedFakeLibusb(refusals=10_000, code=LibusbErrorCode.ACCESS)

    with pytest.raises(LibUsbError) as caught:
        _open_fake_session(monkeypatch, fake)

    assert caught.value.code == LibusbErrorCode.ACCESS
    assert _opening_calls(fake) == ["open", "set_configuration", "close"]
    assert sleeps == []
