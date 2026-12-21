import ctypes
from dataclasses import FrozenInstanceError, dataclass
from typing import TYPE_CHECKING

import pytest

from chestnut_pci.errors import ChestnutError

if TYPE_CHECKING:
    from ctypes import _CArgObject, _Pointer

from chestnut_pci.usb import (
    CHESTNUT_USB_IDS,
    LibUsbError,
    LibusbErrorCode,
    LibusbTransferStatus,
    LibusbTransferType,
    UsbDeviceInfo,
    UsbLinkSpeed,
    _ContextPointer,
    _DeviceListPointer,
    _DevicePointer,
    _HandlePointer,
    _LibusbContext,
    _LibusbDevice,
    _LibusbDeviceDescriptor,
    _LibusbDeviceHandle,
    discover_usb_devices,
)

ERROR_CODE = -6
ONE_CALL = 1
NO_CALLS = 0
TWO_DEVICES = 2


@dataclass(frozen=True, slots=True)
class _DeviceSpec:
    vendor_id: int = 0xADD1
    product_id: int = 0x0001
    bus_number: int = 2
    device_address: int = 7
    product: str = "Chestnut ASM2464PD"
    i_product: int = 1
    i_serial: int = 0
    serial_number: str = ""
    serial_error: int | None = None
    port_path: tuple[int, ...] = ()
    port_error: int | None = None
    speed: int = 0


class _FakeLibusb:
    def __init__(
        self,
        specs: tuple[_DeviceSpec, ...] = (),
        fail_operation: str | None = None,
    ) -> None:
        self.specs = specs
        self.fail_operation = fail_operation
        self.calls: list[str] = []
        self.opened: list[tuple[int, int]] = []
        self.closed_products: list[str] = []
        self.free_unref_flags: list[int] = []
        self._context = _ContextPointer(_LibusbContext())
        self._devices = tuple(_DevicePointer(_LibusbDevice()) for _ in specs)
        self._specs_by_device = {
            ctypes.addressof(device.contents): spec
            for device, spec in zip(self._devices, specs, strict=True)
        }
        self._specs_by_handle: dict[int, _DeviceSpec] = {}
        self._device_list = (_DevicePointer * (len(specs) + 1))(*self._devices)

    def _failure(self, operation: str) -> int:
        self.calls.append(operation)
        return ERROR_CODE if operation == self.fail_operation else 0

    def libusb_init(self, context: "_CArgObject") -> int:
        if (result := self._failure("libusb_init")) < 0:
            return result
        output = ctypes.cast(context, ctypes.POINTER(_ContextPointer))
        output[0] = self._context
        return result

    def libusb_exit(self, context: "_Pointer[_LibusbContext]") -> None:
        assert ctypes.addressof(context.contents) == ctypes.addressof(self._context.contents)
        self.calls.append("libusb_exit")

    def libusb_get_device_list(
        self,
        context: "_Pointer[_LibusbContext]",
        devices: "_CArgObject",
    ) -> int:
        assert ctypes.addressof(context.contents) == ctypes.addressof(self._context.contents)
        if (result := self._failure("libusb_get_device_list")) < 0:
            return result
        output = ctypes.cast(devices, ctypes.POINTER(_DeviceListPointer))
        output[0] = ctypes.cast(self._device_list, _DeviceListPointer)
        return len(self.specs)

    def libusb_free_device_list(
        self,
        devices: "_Pointer[_Pointer[_LibusbDevice]]",
        unref_devices: int,
    ) -> None:
        assert devices
        self.free_unref_flags.append(unref_devices)
        self.calls.append("libusb_free_device_list")

    def _spec_for_device(self, device: "_Pointer[_LibusbDevice]") -> _DeviceSpec:
        return self._specs_by_device[ctypes.addressof(device.contents)]

    def libusb_get_device_descriptor(
        self,
        device: "_Pointer[_LibusbDevice]",
        descriptor: "_CArgObject",
    ) -> int:
        if (result := self._failure("libusb_get_device_descriptor")) < 0:
            return result
        spec = self._spec_for_device(device)
        output = ctypes.cast(descriptor, ctypes.POINTER(_LibusbDeviceDescriptor))
        output.contents.idVendor = spec.vendor_id
        output.contents.idProduct = spec.product_id
        output.contents.iProduct = spec.i_product
        output.contents.iSerialNumber = spec.i_serial
        return result

    def libusb_get_bus_number(self, device: "_Pointer[_LibusbDevice]") -> int:
        self.calls.append("libusb_get_bus_number")
        return self._spec_for_device(device).bus_number

    def libusb_get_device_address(self, device: "_Pointer[_LibusbDevice]") -> int:
        self.calls.append("libusb_get_device_address")
        return self._spec_for_device(device).device_address

    def libusb_open(self, device: "_Pointer[_LibusbDevice]", handle: "_CArgObject") -> int:
        if (result := self._failure("libusb_open")) < 0:
            return result
        spec = self._spec_for_device(device)
        opened_handle = _HandlePointer(_LibusbDeviceHandle())
        self._specs_by_handle[ctypes.addressof(opened_handle.contents)] = spec
        output = ctypes.cast(handle, ctypes.POINTER(_HandlePointer))
        output[0] = opened_handle
        self.opened.append((spec.vendor_id, spec.product_id))
        return result

    def libusb_close(self, handle: "_Pointer[_LibusbDeviceHandle]") -> None:
        spec = self._specs_by_handle[ctypes.addressof(handle.contents)]
        self.closed_products.append(spec.product)
        self.calls.append("libusb_close")

    def libusb_get_string_descriptor_ascii(
        self,
        handle: "_Pointer[_LibusbDeviceHandle]",
        descriptor_index: int,
        data: ctypes.Array[ctypes.c_ubyte],
        length: int,
    ) -> int:
        assert descriptor_index > 0
        assert length >= 1
        spec = self._specs_by_handle[ctypes.addressof(handle.contents)]
        if (result := self._failure("libusb_get_string_descriptor_ascii")) < 0:
            return result
        if descriptor_index == spec.i_serial:
            if spec.serial_error is not None:
                return spec.serial_error
            encoded = spec.serial_number.encode("ascii")
        else:
            assert descriptor_index == spec.i_product
            encoded = spec.product.encode("ascii")
        assert len(encoded) <= length
        ctypes.memmove(data, encoded, len(encoded))
        return len(encoded)


class _TopologyFakeLibusb(_FakeLibusb):
    def libusb_get_port_numbers(
        self,
        device: "_Pointer[_LibusbDevice]",
        port_numbers: ctypes.Array[ctypes.c_uint8],
        port_numbers_len: int,
    ) -> int:
        self.calls.append("libusb_get_port_numbers")
        spec = self._spec_for_device(device)
        if spec.port_error is not None:
            return spec.port_error
        assert len(spec.port_path) <= port_numbers_len
        for idx, port_num in enumerate(spec.port_path):
            port_numbers[idx] = port_num
        return len(spec.port_path)


def _use_fake(monkeypatch: pytest.MonkeyPatch, fake: _FakeLibusb) -> None:
    monkeypatch.setattr("chestnut_pci.usb._load_libusb", lambda: fake)


def test_empty_discovery_releases_context_and_device_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeLibusb()
    _use_fake(monkeypatch, fake)

    assert discover_usb_devices() == ()
    assert fake.calls == [
        "libusb_init",
        "libusb_get_device_list",
        "libusb_free_device_list",
        "libusb_exit",
    ]
    assert fake.free_unref_flags == [1]


def test_discovery_filters_to_both_chestnut_usb_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    known_ids = tuple(CHESTNUT_USB_IDS)
    specs = (
        _DeviceSpec(vendor_id=known_ids[0][0], product_id=known_ids[0][1], product="first"),
        _DeviceSpec(vendor_id=0x1234, product_id=0x5678, product="unrelated"),
        _DeviceSpec(vendor_id=known_ids[1][0], product_id=known_ids[1][1], product="second"),
    )
    fake = _FakeLibusb(specs)
    _use_fake(monkeypatch, fake)

    devices = discover_usb_devices()

    assert tuple((device.vendor_id, device.product_id) for device in devices) == known_ids
    assert tuple(device.product for device in devices) == ("first", "second")
    assert fake.opened == [known_ids[0], known_ids[1]]


def test_discovery_returns_frozen_slotted_metadata_and_location(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = _DeviceSpec(bus_number=4, device_address=19, product="Chestnut adapter")
    _use_fake(monkeypatch, _FakeLibusb((spec,)))

    devices = discover_usb_devices()

    assert devices == (
        UsbDeviceInfo(
            vendor_id=0xADD1,
            product_id=0x0001,
            bus_number=4,
            device_address=19,
            product="Chestnut adapter",
        ),
    )
    device = devices[0]
    assert device.location == "usb:4-19"
    assert not hasattr(device, "__dict__")
    with pytest.raises(FrozenInstanceError):
        setattr(device, "product", "changed")  # noqa: B010 - verify runtime immutability


@pytest.mark.parametrize(
    ("operation", "close_calls", "free_calls", "exit_calls"),
    [
        ("libusb_init", NO_CALLS, NO_CALLS, NO_CALLS),
        ("libusb_get_device_list", NO_CALLS, NO_CALLS, ONE_CALL),
        ("libusb_get_device_descriptor", NO_CALLS, ONE_CALL, ONE_CALL),
        ("libusb_open", NO_CALLS, ONE_CALL, ONE_CALL),
        ("libusb_get_string_descriptor_ascii", ONE_CALL, ONE_CALL, ONE_CALL),
    ],
)
def test_negative_libusb_status_has_context_and_balanced_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    close_calls: int,
    free_calls: int,
    exit_calls: int,
) -> None:
    fake = _FakeLibusb((_DeviceSpec(),), fail_operation=operation)
    _use_fake(monkeypatch, fake)

    with pytest.raises(LibUsbError) as caught:
        discover_usb_devices()

    assert isinstance(caught.value, ChestnutError)
    assert caught.value.operation == operation
    assert caught.value.code == ERROR_CODE
    assert str(caught.value) == f"{operation} failed with libusb error code {ERROR_CODE}"
    assert fake.calls.count("libusb_close") == close_calls
    assert fake.calls.count("libusb_free_device_list") == free_calls
    assert fake.calls.count("libusb_exit") == exit_calls


def test_successful_discovery_closes_each_open_handle_before_list_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeLibusb(
        (
            _DeviceSpec(product="first"),
            _DeviceSpec(vendor_id=0x3801, product="second"),
        )
    )
    _use_fake(monkeypatch, fake)

    devices = discover_usb_devices()

    assert len(devices) == TWO_DEVICES
    assert fake.closed_products == ["first", "second"]
    assert fake.free_unref_flags == [1]
    assert fake.calls[-2:] == ["libusb_free_device_list", "libusb_exit"]
    assert fake.calls.count("libusb_close") == TWO_DEVICES


def test_discovery_populates_optional_product_best_effort_serial_and_port_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    specs = (
        _DeviceSpec(
            bus_number=1,
            device_address=3,
            product="ignored",
            i_product=0,
            i_serial=0,
            port_path=(1, 4, 2),
        ),
        _DeviceSpec(
            bus_number=2,
            device_address=5,
            product="Chestnut ASM2464PD",
            i_product=1,
            i_serial=2,
            serial_number="1a2b3c4d",
            port_path=(3, 1),
        ),
        _DeviceSpec(
            vendor_id=0x3801,
            bus_number=2,
            device_address=9,
            product="Chestnut recovery",
            i_product=1,
            i_serial=2,
            serial_error=-9,
            port_error=-5,
        ),
    )
    fake = _TopologyFakeLibusb(specs)
    _use_fake(monkeypatch, fake)

    devices = discover_usb_devices()

    assert devices == (
        UsbDeviceInfo(
            vendor_id=0xADD1,
            product_id=0x0001,
            bus_number=1,
            device_address=3,
            product="",
            serial_number="",
            port_path=(1, 4, 2),
        ),
        UsbDeviceInfo(
            vendor_id=0xADD1,
            product_id=0x0001,
            bus_number=2,
            device_address=5,
            product="Chestnut ASM2464PD",
            serial_number="1a2b3c4d",
            port_path=(3, 1),
        ),
        UsbDeviceInfo(
            vendor_id=0x3801,
            product_id=0x0001,
            bus_number=2,
            device_address=9,
            product="Chestnut recovery",
            serial_number="",
            port_path=(),
        ),
    )
    # Device 0 skipped string reads; devices 1 and 2 each read product + serial (4 total).
    assert fake.calls.count("libusb_get_string_descriptor_ascii") == 4
    assert fake.calls.count("libusb_get_port_numbers") == 3
    assert tuple(d.stable_id for d in devices) == ("usb-1-p1.4.2", "1a2b3c4d", "usb-2-9")


class _SpeedFakeLibusb(_TopologyFakeLibusb):
    def libusb_get_device_speed(self, device: "_Pointer[_LibusbDevice]") -> int:
        self.calls.append("libusb_get_device_speed")
        return self._spec_for_device(device).speed


def test_discovery_reports_the_negotiated_usb_speed(monkeypatch: pytest.MonkeyPatch) -> None:
    # libusb codes: 3 High, 4 Super, 5 Super Plus, 6 Super Plus x2, anything else unknown.
    codes = (3, 4, 5, 6, 0, 99, -1)
    specs = tuple(
        _DeviceSpec(bus_number=1, device_address=index + 1, i_product=0, speed=code)
        for index, code in enumerate(codes)
    )
    fake = _SpeedFakeLibusb(specs)
    _use_fake(monkeypatch, fake)

    devices = discover_usb_devices()

    assert tuple(device.usb_speed for device in devices) == (
        UsbLinkSpeed.HIGH_480M,
        UsbLinkSpeed.SUPER_5G,
        UsbLinkSpeed.SUPER_PLUS_10G_20G,
        UsbLinkSpeed.SUPER_PLUS_X2_20G,
        UsbLinkSpeed.UNKNOWN,
        UsbLinkSpeed.UNKNOWN,
        UsbLinkSpeed.UNKNOWN,
    )
    assert fake.calls.count("libusb_get_device_speed") == len(codes)


def test_discovery_without_the_speed_symbol_reports_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_fake(monkeypatch, _TopologyFakeLibusb((_DeviceSpec(speed=5),)))

    (device,) = discover_usb_devices()

    assert device.usb_speed is UsbLinkSpeed.UNKNOWN
    assert device.usb_speed.is_superspeed is False


def test_usb_link_speed_labels_ordering_and_nominal_rate() -> None:
    assert [speed.value for speed in UsbLinkSpeed] == [0, 1, 2, 3, 4, 5, 6]
    assert UsbLinkSpeed.HIGH_480M.label == "High Speed 480 Mbps (USB 2.0)"
    assert UsbLinkSpeed.SUPER_5G.label == "SuperSpeed 5 Gbps"
    assert UsbLinkSpeed.SUPER_PLUS_10G_20G.label == "SuperSpeedPlus 10/20 Gbps"
    assert UsbLinkSpeed.SUPER_PLUS_X2_20G.label == "SuperSpeedPlus 20 Gbps"
    assert UsbLinkSpeed.UNKNOWN.label == "unknown"
    assert [speed.is_superspeed for speed in UsbLinkSpeed] == [
        False,
        False,
        False,
        False,
        True,
        True,
        True,
    ]
    assert UsbLinkSpeed.UNKNOWN.nominal_mbps is None
    assert UsbLinkSpeed.HIGH_480M.nominal_mbps == 480.0
    assert UsbLinkSpeed.SUPER_PLUS_10G_20G.nominal_mbps == 10_000.0
    assert UsbLinkSpeed.SUPER_PLUS_X2_20G.nominal_mbps == 20_000.0
    assert UsbLinkSpeed.HIGH_480M < UsbLinkSpeed.SUPER_5G


def test_speed_is_not_part_of_device_identity_and_firmware_build_needs_the_custom_prefix() -> None:
    fast = UsbDeviceInfo(
        vendor_id=0x3801,
        product_id=0x0001,
        bus_number=0,
        device_address=1,
        product="custom 8516b768-CLEAN",
        serial_number="1a2b3c4d",
        usb_speed=UsbLinkSpeed.SUPER_PLUS_10G_20G,
    )
    slow = UsbDeviceInfo(
        vendor_id=0x3801,
        product_id=0x0001,
        bus_number=0,
        device_address=1,
        product="custom 8516b768-CLEAN",
        serial_number="1a2b3c4d",
        usb_speed=UsbLinkSpeed.HIGH_480M,
    )
    stock = UsbDeviceInfo(
        vendor_id=0xADD1,
        product_id=0x0001,
        bus_number=0,
        device_address=2,
        product="Chestnut ASM2464PD",
    )

    # The same dock re-enumerating at another speed is still the same device.
    assert fast == slow
    assert hash(fast) == hash(slow)
    assert fast.stable_id == slow.stable_id
    assert fast.firmware_version == "8516b768-CLEAN"
    assert stock.firmware_version == ""
    assert stock.usb_speed is UsbLinkSpeed.UNKNOWN


def test_libusb_int_enums_match_c_header_codes() -> None:
    assert [member.value for member in LibusbTransferType] == [0, 1, 2, 3]
    assert [member.value for member in LibusbTransferStatus] == [0, 1, 2, 3, 4, 5, 6]
    assert LibusbTransferType.BULK == 2
    assert LibusbTransferStatus.TIMED_OUT == 2
    assert LibusbErrorCode.SUCCESS == 0
    assert LibusbErrorCode.IO == -1
    assert LibusbErrorCode.NO_DEVICE == -4
    assert LibusbErrorCode.NOT_FOUND == -5
    assert LibusbErrorCode.BUSY == -6
    assert LibusbErrorCode.TIMEOUT == -7
    assert LibusbErrorCode.OVERFLOW == -8
    assert LibusbErrorCode.PIPE == -9
    assert LibusbErrorCode.INTERRUPTED == -10
    assert LibusbErrorCode.NO_MEM == -11
    assert LibusbErrorCode.NOT_SUPPORTED == -12
    assert LibusbErrorCode.OTHER == -99
    assert str(LibusbErrorCode.TIMEOUT) == "-7"
