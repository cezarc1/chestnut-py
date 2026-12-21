import contextlib
import ctypes
import ctypes.util
import re
import sys
from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING, Protocol, assert_never, cast

from chestnut_pci.errors import ChestnutError, DeviceDisconnectedError, LibUsbError

if TYPE_CHECKING:
    from collections.abc import Callable
    from ctypes import _CArgObject, _Pointer

CHESTNUT_USB_IDS = frozenset({(0xADD1, 0x0001), (0x3801, 0x0001)})


class LibusbTransferType(IntEnum):
    """libusb ``libusb_transfer_type`` codes."""

    CONTROL = 0
    ISOCHRONOUS = 1
    BULK = 2
    INTERRUPT = 3


class LibusbTransferStatus(IntEnum):
    """libusb ``libusb_transfer_status`` codes."""

    COMPLETED = 0
    ERROR = 1
    TIMED_OUT = 2
    CANCELLED = 3
    STALL = 4
    NO_DEVICE = 5
    OVERFLOW = 6


class LibusbErrorCode(IntEnum):
    """libusb ``libusb_error`` return codes."""

    SUCCESS = 0
    IO = -1
    INVALID_PARAM = -2
    ACCESS = -3
    NO_DEVICE = -4
    NOT_FOUND = -5
    BUSY = -6
    TIMEOUT = -7
    OVERFLOW = -8
    PIPE = -9
    INTERRUPTED = -10
    NO_MEM = -11
    NOT_SUPPORTED = -12
    OTHER = -99


_PRODUCT_BUFFER_SIZE = 256
_PORT_BUFFER_SIZE = 16
_SERIAL_SANITIZE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_LIBRARY_NAMES = (
    "/opt/homebrew/lib/libusb-1.0.dylib",
    "/usr/local/lib/libusb-1.0.dylib",
    "libusb-1.0.dylib",
    "libusb-1.0.so.0",
    "libusb-1.0.so",
    "libusb-1.0.dll",
)


_CUSTOM_FIRMWARE_PRODUCT_PREFIX = "custom "


class UsbLinkSpeed(IntEnum):
    """Negotiated USB speed; the values are libusb's ``libusb_speed`` codes."""

    UNKNOWN = 0
    LOW_1_5M = 1
    FULL_12M = 2
    HIGH_480M = 3
    SUPER_5G = 4
    # libusb before 1.0.27 reports the two-lane 20 Gbps mode with this code as well.
    SUPER_PLUS_10G_20G = 5
    SUPER_PLUS_X2_20G = 6

    @classmethod
    def from_libusb(cls, code: int) -> "UsbLinkSpeed":
        try:
            return cls(code)
        except ValueError:
            return cls.UNKNOWN

    @property
    def label(self) -> str:
        match self:
            case UsbLinkSpeed.UNKNOWN:
                return "unknown"
            case UsbLinkSpeed.LOW_1_5M:
                return "Low Speed 1.5 Mbps"
            case UsbLinkSpeed.FULL_12M:
                return "Full Speed 12 Mbps"
            case UsbLinkSpeed.HIGH_480M:
                return "High Speed 480 Mbps (USB 2.0)"
            case UsbLinkSpeed.SUPER_5G:
                return "SuperSpeed 5 Gbps"
            case UsbLinkSpeed.SUPER_PLUS_10G_20G:
                return "SuperSpeedPlus 10/20 Gbps"
            case UsbLinkSpeed.SUPER_PLUS_X2_20G:
                return "SuperSpeedPlus 20 Gbps"
            case unreachable:
                assert_never(unreachable)

    @property
    def is_superspeed(self) -> bool:
        return self >= UsbLinkSpeed.SUPER_5G

    @property
    def nominal_mbps(self) -> float | None:
        match self:
            case UsbLinkSpeed.UNKNOWN:
                return None
            case UsbLinkSpeed.LOW_1_5M:
                return 1.5
            case UsbLinkSpeed.FULL_12M:
                return 12.0
            case UsbLinkSpeed.HIGH_480M:
                return 480.0
            case UsbLinkSpeed.SUPER_5G:
                return 5_000.0
            case UsbLinkSpeed.SUPER_PLUS_10G_20G:
                return 10_000.0
            case UsbLinkSpeed.SUPER_PLUS_X2_20G:
                return 20_000.0
            case unreachable:
                assert_never(unreachable)


@dataclass(frozen=True, slots=True)
class UsbDeviceInfo:
    vendor_id: int
    product_id: int
    bus_number: int
    device_address: int
    product: str
    serial_number: str = ""
    port_path: tuple[int, ...] = ()
    # A reading, not identity: the same dock can re-enumerate at another speed.
    usb_speed: UsbLinkSpeed = field(default=UsbLinkSpeed.UNKNOWN, compare=False)

    @property
    def location(self) -> str:
        return f"usb:{self.bus_number}-{self.device_address}"

    @property
    def firmware_version(self) -> str:
        """Bridge firmware build from the product string, or "" when it does not carry one."""
        if not self.product.startswith(_CUSTOM_FIRMWARE_PRODUCT_PREFIX):
            return ""
        return self.product[len(_CUSTOM_FIRMWARE_PRODUCT_PREFIX) :].strip()

    @property
    def stable_id(self) -> str:
        raw = self.serial_number.strip()
        sanitized = _SERIAL_SANITIZE_RE.sub("-", raw).strip("-")
        if sanitized:
            return sanitized
        if self.port_path:
            ports = ".".join(str(port) for port in self.port_path)
            return f"usb-{self.bus_number}-p{ports}"
        return f"usb-{self.bus_number}-{self.device_address}"


class _LibusbContext(ctypes.Structure):
    pass


class _LibusbDevice(ctypes.Structure):
    pass


class _LibusbDeviceHandle(ctypes.Structure):
    pass


class _LibusbDeviceDescriptor(ctypes.Structure):
    _fields_ = [
        ("bLength", ctypes.c_uint8),
        ("bDescriptorType", ctypes.c_uint8),
        ("bcdUSB", ctypes.c_uint16),
        ("bDeviceClass", ctypes.c_uint8),
        ("bDeviceSubClass", ctypes.c_uint8),
        ("bDeviceProtocol", ctypes.c_uint8),
        ("bMaxPacketSize0", ctypes.c_uint8),
        ("idVendor", ctypes.c_uint16),
        ("idProduct", ctypes.c_uint16),
        ("bcdDevice", ctypes.c_uint16),
        ("iManufacturer", ctypes.c_uint8),
        ("iProduct", ctypes.c_uint8),
        ("iSerialNumber", ctypes.c_uint8),
        ("bNumConfigurations", ctypes.c_uint8),
    ]


_ContextPointer = ctypes.POINTER(_LibusbContext)
_DevicePointer = ctypes.POINTER(_LibusbDevice)
_DeviceListPointer = ctypes.POINTER(_DevicePointer)
_HandlePointer = ctypes.POINTER(_LibusbDeviceHandle)

if sys.platform == "darwin":

    class _Timeval(ctypes.Structure):
        _fields_ = [
            ("tv_sec", ctypes.c_long),
            ("tv_usec", ctypes.c_int32),
        ]
else:

    class _Timeval(ctypes.Structure):
        _fields_ = [
            ("tv_sec", ctypes.c_long),
            ("tv_usec", ctypes.c_long),
        ]


class _LibusbTransfer(ctypes.Structure):
    if TYPE_CHECKING:
        dev_handle: _Pointer[_LibusbDeviceHandle]
        flags: int
        endpoint: int
        type: int
        timeout: int
        status: int
        length: int
        actual_length: int
        callback: "Callable[[_Pointer[_LibusbTransfer]], None]"
        user_data: int | None
        buffer: _Pointer[ctypes.c_ubyte]
        num_iso_packets: int


_TransferPointer = ctypes.POINTER(_LibusbTransfer)
_TransferCallback = ctypes.CFUNCTYPE(None, _TransferPointer)

_LibusbTransfer._fields_ = [
    ("dev_handle", _HandlePointer),
    ("flags", ctypes.c_uint8),
    ("endpoint", ctypes.c_uint8),
    ("type", ctypes.c_uint8),
    ("timeout", ctypes.c_uint),
    ("status", ctypes.c_int),
    ("length", ctypes.c_int),
    ("actual_length", ctypes.c_int),
    ("callback", _TransferCallback),
    ("user_data", ctypes.c_void_p),
    ("buffer", ctypes.POINTER(ctypes.c_ubyte)),
    ("num_iso_packets", ctypes.c_int),
]


class _LibusbApi(Protocol):
    def libusb_init(self, context: "_CArgObject") -> int: ...

    def libusb_exit(self, context: "_Pointer[_LibusbContext]") -> None: ...

    def libusb_get_device_list(
        self,
        context: "_Pointer[_LibusbContext]",
        devices: "_CArgObject",
    ) -> int: ...

    def libusb_free_device_list(
        self,
        devices: "_Pointer[_Pointer[_LibusbDevice]]",
        unref_devices: int,
    ) -> None: ...

    def libusb_get_device_descriptor(
        self,
        device: "_Pointer[_LibusbDevice]",
        descriptor: "_CArgObject",
    ) -> int: ...

    def libusb_get_bus_number(self, device: "_Pointer[_LibusbDevice]") -> int: ...

    def libusb_get_device_address(self, device: "_Pointer[_LibusbDevice]") -> int: ...

    def libusb_get_port_numbers(
        self,
        device: "_Pointer[_LibusbDevice]",
        port_numbers: ctypes.Array[ctypes.c_uint8],
        port_numbers_len: int,
    ) -> int: ...

    def libusb_open(self, device: "_Pointer[_LibusbDevice]", handle: "_CArgObject") -> int: ...

    def libusb_close(self, handle: "_Pointer[_LibusbDeviceHandle]") -> None: ...

    def libusb_get_string_descriptor_ascii(
        self,
        handle: "_Pointer[_LibusbDeviceHandle]",
        descriptor_index: int,
        data: ctypes.Array[ctypes.c_ubyte],
        length: int,
    ) -> int: ...

    def libusb_set_configuration(
        self,
        handle: "_Pointer[_LibusbDeviceHandle]",
        configuration: int,
    ) -> int: ...

    def libusb_claim_interface(
        self,
        handle: "_Pointer[_LibusbDeviceHandle]",
        interface_number: int,
    ) -> int: ...

    def libusb_release_interface(
        self,
        handle: "_Pointer[_LibusbDeviceHandle]",
        interface_number: int,
    ) -> int: ...

    def libusb_set_interface_alt_setting(
        self,
        handle: "_Pointer[_LibusbDeviceHandle]",
        interface_number: int,
        alternate_setting: int,
    ) -> int: ...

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
    ) -> int: ...

    def libusb_bulk_transfer(  # noqa: PLR0913, PLR0917
        self,
        handle: "_Pointer[_LibusbDeviceHandle]",
        endpoint: int,
        data: ctypes.Array[ctypes.c_ubyte],
        length: int,
        transferred: "_CArgObject",
        timeout: int,
    ) -> int: ...

    def libusb_alloc_transfer(self, iso_packets: int) -> "_Pointer[_LibusbTransfer]": ...

    def libusb_free_transfer(self, transfer: "_Pointer[_LibusbTransfer]") -> None: ...

    def libusb_submit_transfer(self, transfer: "_Pointer[_LibusbTransfer]") -> int: ...

    def libusb_cancel_transfer(self, transfer: "_Pointer[_LibusbTransfer]") -> int: ...

    def libusb_handle_events_timeout_completed(
        self,
        context: "_Pointer[_LibusbContext]",
        tv: "_CArgObject",
        completed: "_CArgObject",
    ) -> int: ...

    def libusb_clear_halt(
        self,
        handle: "_Pointer[_LibusbDeviceHandle]",
        endpoint: int,
    ) -> int: ...


def _configure_async_signatures(library: ctypes.CDLL) -> None:
    library.libusb_alloc_transfer.argtypes = [ctypes.c_int]
    library.libusb_alloc_transfer.restype = _TransferPointer
    library.libusb_free_transfer.argtypes = [_TransferPointer]
    library.libusb_free_transfer.restype = None
    library.libusb_submit_transfer.argtypes = [_TransferPointer]
    library.libusb_submit_transfer.restype = ctypes.c_int
    library.libusb_cancel_transfer.argtypes = [_TransferPointer]
    library.libusb_cancel_transfer.restype = ctypes.c_int
    library.libusb_handle_events_timeout_completed.argtypes = [
        _ContextPointer,
        ctypes.POINTER(_Timeval),
        ctypes.POINTER(ctypes.c_int),
    ]
    library.libusb_handle_events_timeout_completed.restype = ctypes.c_int
    library.libusb_clear_halt.argtypes = [_HandlePointer, ctypes.c_uint8]
    library.libusb_clear_halt.restype = ctypes.c_int


def _load_libusb() -> _LibusbApi:
    discovered_name = ctypes.util.find_library("usb-1.0")
    names = (discovered_name, *_LIBRARY_NAMES) if discovered_name is not None else _LIBRARY_NAMES
    last_error: OSError | None = None
    for name in names:
        try:
            library = ctypes.CDLL(name)
        except OSError as error:
            last_error = error
            continue

        library.libusb_init.argtypes = [ctypes.POINTER(_ContextPointer)]
        library.libusb_init.restype = ctypes.c_int
        library.libusb_exit.argtypes = [_ContextPointer]
        library.libusb_exit.restype = None
        library.libusb_get_device_list.argtypes = [
            _ContextPointer,
            ctypes.POINTER(_DeviceListPointer),
        ]
        library.libusb_get_device_list.restype = ctypes.c_ssize_t
        library.libusb_free_device_list.argtypes = [_DeviceListPointer, ctypes.c_int]
        library.libusb_free_device_list.restype = None
        library.libusb_get_device_descriptor.argtypes = [
            _DevicePointer,
            ctypes.POINTER(_LibusbDeviceDescriptor),
        ]
        library.libusb_get_device_descriptor.restype = ctypes.c_int
        library.libusb_get_bus_number.argtypes = [_DevicePointer]
        library.libusb_get_bus_number.restype = ctypes.c_uint8
        library.libusb_get_device_address.argtypes = [_DevicePointer]
        library.libusb_get_device_address.restype = ctypes.c_uint8
        library.libusb_get_port_numbers.argtypes = [
            _DevicePointer,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
        ]
        library.libusb_get_port_numbers.restype = ctypes.c_int
        library.libusb_get_device_speed.argtypes = [_DevicePointer]
        library.libusb_get_device_speed.restype = ctypes.c_int
        library.libusb_open.argtypes = [_DevicePointer, ctypes.POINTER(_HandlePointer)]
        library.libusb_open.restype = ctypes.c_int
        library.libusb_close.argtypes = [_HandlePointer]
        library.libusb_close.restype = None
        library.libusb_get_string_descriptor_ascii.argtypes = [
            _HandlePointer,
            ctypes.c_uint8,
            ctypes.POINTER(ctypes.c_ubyte),
            ctypes.c_int,
        ]
        library.libusb_get_string_descriptor_ascii.restype = ctypes.c_int
        library.libusb_set_configuration.argtypes = [_HandlePointer, ctypes.c_int]
        library.libusb_set_configuration.restype = ctypes.c_int
        library.libusb_claim_interface.argtypes = [_HandlePointer, ctypes.c_int]
        library.libusb_claim_interface.restype = ctypes.c_int
        library.libusb_release_interface.argtypes = [_HandlePointer, ctypes.c_int]
        library.libusb_release_interface.restype = ctypes.c_int
        library.libusb_set_interface_alt_setting.argtypes = [
            _HandlePointer,
            ctypes.c_int,
            ctypes.c_int,
        ]
        library.libusb_set_interface_alt_setting.restype = ctypes.c_int
        library.libusb_control_transfer.argtypes = [
            _HandlePointer,
            ctypes.c_uint8,
            ctypes.c_uint8,
            ctypes.c_uint16,
            ctypes.c_uint16,
            ctypes.POINTER(ctypes.c_ubyte),
            ctypes.c_uint16,
            ctypes.c_uint,
        ]
        library.libusb_control_transfer.restype = ctypes.c_int
        library.libusb_bulk_transfer.argtypes = [
            _HandlePointer,
            ctypes.c_uint8,
            ctypes.POINTER(ctypes.c_ubyte),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_uint,
        ]
        library.libusb_bulk_transfer.restype = ctypes.c_int
        _configure_async_signatures(library)
        return cast("_LibusbApi", library)

    msg = "Unable to load libusb-1.0; install the libusb library to discover Chestnut adapters"
    raise ChestnutError(msg) from last_error


def _check(operation: str, code: int) -> int:
    if code < 0:
        raise LibUsbError(operation, code)
    return code


def _read_string_descriptor(
    libusb: _LibusbApi,
    handle: "_Pointer[_LibusbDeviceHandle]",
    descriptor_index: int,
) -> tuple[int, str]:
    buffer = (ctypes.c_ubyte * _PRODUCT_BUFFER_SIZE)()
    length = libusb.libusb_get_string_descriptor_ascii(
        handle,
        descriptor_index,
        buffer,
        len(buffer),
    )
    if length <= 0:
        return length, ""
    return length, bytes(buffer[:length]).decode("ascii", errors="replace")


def _read_product(
    libusb: _LibusbApi,
    handle: "_Pointer[_LibusbDeviceHandle]",
    descriptor_index: int,
) -> str:
    if descriptor_index <= 0:
        return ""
    length, text = _read_string_descriptor(libusb, handle, descriptor_index)
    _check("libusb_get_string_descriptor_ascii", length)
    return text


def _read_serial_number(
    libusb: _LibusbApi,
    handle: "_Pointer[_LibusbDeviceHandle]",
    descriptor_index: int,
) -> str:
    if descriptor_index <= 0:
        return ""
    _, text = _read_string_descriptor(libusb, handle, descriptor_index)
    return text


def _read_port_path(
    libusb: _LibusbApi,
    device: "_Pointer[_LibusbDevice]",
) -> tuple[int, ...]:
    get_port_numbers = getattr(libusb, "libusb_get_port_numbers", None)
    if get_port_numbers is None:
        return ()
    port_buffer = (ctypes.c_uint8 * _PORT_BUFFER_SIZE)()
    depth = int(get_port_numbers(device, port_buffer, len(port_buffer)))
    if depth <= 0:
        return ()
    return tuple(int(port_buffer[idx]) for idx in range(min(depth, len(port_buffer))))


def _read_usb_speed(
    libusb: _LibusbApi,
    device: "_Pointer[_LibusbDevice]",
) -> UsbLinkSpeed:
    get_device_speed = getattr(libusb, "libusb_get_device_speed", None)
    if get_device_speed is None:
        return UsbLinkSpeed.UNKNOWN
    return UsbLinkSpeed.from_libusb(int(get_device_speed(device)))


def _inspect_device(
    libusb: _LibusbApi,
    device: "_Pointer[_LibusbDevice]",
) -> UsbDeviceInfo | None:
    descriptor = _LibusbDeviceDescriptor()
    _check(
        "libusb_get_device_descriptor",
        libusb.libusb_get_device_descriptor(device, ctypes.byref(descriptor)),
    )
    if (descriptor.idVendor, descriptor.idProduct) not in CHESTNUT_USB_IDS:
        return None

    handle = _HandlePointer()
    _check("libusb_open", libusb.libusb_open(device, ctypes.byref(handle)))
    try:
        product = _read_product(libusb, handle, descriptor.iProduct)
        serial_number = _read_serial_number(libusb, handle, descriptor.iSerialNumber)
    finally:
        libusb.libusb_close(handle)

    return UsbDeviceInfo(
        vendor_id=descriptor.idVendor,
        product_id=descriptor.idProduct,
        bus_number=libusb.libusb_get_bus_number(device),
        device_address=libusb.libusb_get_device_address(device),
        product=product,
        serial_number=serial_number,
        port_path=_read_port_path(libusb, device),
        usb_speed=_read_usb_speed(libusb, device),
    )


def discover_usb_devices() -> tuple[UsbDeviceInfo, ...]:
    libusb = _load_libusb()
    with contextlib.ExitStack() as stack:
        context = _ContextPointer()
        _check("libusb_init", libusb.libusb_init(ctypes.byref(context)))
        stack.callback(libusb.libusb_exit, context)

        devices = _DeviceListPointer()
        count = _check(
            "libusb_get_device_list",
            libusb.libusb_get_device_list(context, ctypes.byref(devices)),
        )
        stack.callback(libusb.libusb_free_device_list, devices, 1)

        return tuple(
            info
            for index in range(count)
            if (info := _inspect_device(libusb, devices[index])) is not None
        )


__all__ = [
    "CHESTNUT_USB_IDS",
    "DeviceDisconnectedError",
    "LibUsbError",
    "LibusbErrorCode",
    "LibusbTransferStatus",
    "LibusbTransferType",
    "UsbDeviceInfo",
    "UsbLinkSpeed",
    "discover_usb_devices",
]
