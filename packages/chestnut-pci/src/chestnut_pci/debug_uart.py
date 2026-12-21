import contextlib
import ctypes
import fcntl
import math
import os
import select
import struct
import sys
import termios
import time
from ctypes import _Pointer
from pathlib import Path
from typing import cast

from chestnut_pci.errors import ChestnutError
from chestnut_pci.usb import (
    CHESTNUT_USB_IDS,
    LibUsbError,
    UsbDeviceInfo,
    _check,
    _ContextPointer,
    _DeviceListPointer,
    _HandlePointer,
    _LibusbApi,
    _LibusbDevice,
    _LibusbDeviceDescriptor,
    _LibusbDeviceHandle,
    _load_libusb,
    discover_usb_devices,
)

DARWIN_IOSSIOSPEED = 0x80085402
DEBUG_UART_BAUD_RATE = 921_600
FT230X_USB_ID = (0x0403, 0x6015)

_DEFAULT_DEV_DIR = Path("/dev")
_UART_READ_CHUNK_SIZE = 4096
_TERMIOS_CC_INDEX = 6

_FTDI_VENDOR_IN = 0xC0
_FTDI_VENDOR_OUT = 0x40
_FTDI_SIO_SET_BITMODE = 0x0B
_FTDI_SIO_READ_EEPROM = 0x90
_FTDI_EEPROM_WORD_0D = 0x0D
_FTDI_EEPROM_WORD_0E = 0x0E
_FTDI_EEPROM_WORD_BYTES = 2
_FTDI_CBUS_GPIO_MODE = 0x08
# CBUS bitbang (0x20 << 8): actively drive CBUS1=0 (normal SPI boot, never bootloader)
# while pulsing CBUS2 (CBUS_RESET): dir=0x60 (CBUS1|CBUS2 output), data=0x04 -> 0x00.
_FTDI_CBUS_ASSERT_RESET = 0x2064
_FTDI_CBUS_RELEASE_RESET = 0x2060
_FTDI_CBUS_RESTORE_UART = 0x0000
_FTDI_CTRL_TIMEOUT_MS = 1000
_FTDI_POST_RELEASE_SETTLE_S = 0.05
_BRIDGE_DISCONNECT_SETTLE_S = 0.2
_BRIDGE_POLL_INTERVAL_S = 0.1


class DebugUartError(ChestnutError):
    pass


def discover_debug_uarts(*, dev_dir: Path = _DEFAULT_DEV_DIR) -> tuple[Path, ...]:
    if not dev_dir.exists():
        return ()
    return tuple(sorted(dev_dir.glob("cu.usbserial-*")))


def _validate_snapshot_args(duration_s: float, max_bytes: int) -> None:
    if (
        isinstance(duration_s, bool)
        or not isinstance(duration_s, (int, float))
        or not math.isfinite(duration_s)
        or duration_s < 0
    ):
        msg = f"duration_s must be a nonnegative finite number, got {duration_s!r}"
        raise DebugUartError(msg)
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        msg = f"max_bytes must be a positive int, got {max_bytes!r}"
        raise DebugUartError(msg)


def _resolve_uart_port(port: Path | None) -> Path:
    if port is not None:
        return port
    ports = discover_debug_uarts()
    if not ports:
        msg = "No Chestnut debug UART (/dev/cu.usbserial-*) discovered"
        raise DebugUartError(msg)
    if len(ports) > 1:
        joined = ", ".join(str(candidate) for candidate in ports)
        msg = f"Multiple debug UART devices discovered ({joined}); pass port explicitly"
        raise DebugUartError(msg)
    return ports[0]


def _configure_darwin_uart(fd: int, port: Path, *, flush_stale_rx: bool) -> None:
    try:
        raw_cc = cast("list[bytes | int]", termios.tcgetattr(fd)[_TERMIOS_CC_INDEX])
        cc: list[bytes | int] = list(raw_cc)
        cc[termios.VMIN] = 0
        cc[termios.VTIME] = 0
        cflag = (termios.CLOCAL | termios.CREAD | termios.CS8) & ~termios.HUPCL
        attrs: list[int | list[bytes | int]] = [
            0,
            0,
            cflag,
            0,
            termios.B230400,
            termios.B230400,
            cc,
        ]
        termios.tcsetattr(fd, termios.TCSANOW, attrs)
        # 64-bit Darwin speed_t is unsigned long (8 bytes little-endian on arm64).
        fcntl.ioctl(fd, DARWIN_IOSSIOSPEED, struct.pack("<Q", DEBUG_UART_BAUD_RATE))
        if flush_stale_rx:
            termios.tcflush(fd, termios.TCIFLUSH)
    except (OSError, termios.error) as error:
        msg = f"Failed to configure debug UART {port} at {DEBUG_UART_BAUD_RATE} baud: {error}"
        raise DebugUartError(msg) from error


def _wait_uart_readable(fd: int, port: Path, timeout_s: float) -> bool | None:
    try:
        readable, _, _ = select.select([fd], [], [], timeout_s)
    except InterruptedError:
        return None
    except OSError as error:
        msg = f"Failed while polling debug UART {port}: {error}"
        raise DebugUartError(msg) from error
    return bool(readable)


def _read_uart_chunk(fd: int, port: Path, limit: int) -> bytes | None:
    try:
        return os.read(fd, min(_UART_READ_CHUNK_SIZE, limit))
    except (BlockingIOError, InterruptedError):
        return None
    except OSError as error:
        msg = f"Failed reading debug UART {port}: {error}"
        raise DebugUartError(msg) from error


def _drain_uart_fd(fd: int, port: Path, *, duration_s: float, max_bytes: int) -> bytes:
    payload = bytearray()
    deadline = time.monotonic() + duration_s
    first_poll = True
    while len(payload) < max_bytes:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0 and not first_poll:
            break
        first_poll = False
        ready = _wait_uart_readable(fd, port, max(0.0, remaining))
        if ready is None:
            continue
        if not ready:
            break
        chunk = _read_uart_chunk(fd, port, max_bytes - len(payload))
        if chunk is None:
            continue
        if not chunk:
            break
        payload.extend(chunk)
    return bytes(payload)


def read_debug_uart_snapshot(
    port: Path | None = None,
    *,
    duration_s: float = 0.1,
    max_bytes: int = 8192,
    flush_stale_rx: bool = True,
) -> str:
    if sys.platform != "darwin":
        msg = f"Debug UART 921600-baud IOSSIOSPEED snapshot requires darwin, got {sys.platform!r}"
        raise DebugUartError(msg)
    _validate_snapshot_args(duration_s, max_bytes)
    resolved_port = _resolve_uart_port(port)
    try:
        fd = os.open(resolved_port, os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK)
    except OSError as error:
        msg = f"Unable to open debug UART {resolved_port}: {error}"
        raise DebugUartError(msg) from error
    try:
        _configure_darwin_uart(fd, resolved_port, flush_stale_rx=flush_stale_rx)
        raw = _drain_uart_fd(fd, resolved_port, duration_s=duration_s, max_bytes=max_bytes)
    finally:
        os.close(fd)
    return raw.decode("utf-8", errors="replace")


def _validate_reset_args(pulse_s: float, wait_timeout_s: float) -> None:
    if (
        isinstance(pulse_s, bool)
        or not isinstance(pulse_s, (int, float))
        or not math.isfinite(pulse_s)
        or pulse_s <= 0
    ):
        msg = f"pulse_s must be a positive finite number, got {pulse_s!r}"
        raise DebugUartError(msg)
    if (
        isinstance(wait_timeout_s, bool)
        or not isinstance(wait_timeout_s, (int, float))
        or not math.isfinite(wait_timeout_s)
        or wait_timeout_s < 0
    ):
        msg = f"wait_timeout_s must be a nonnegative finite number, got {wait_timeout_s!r}"
        raise DebugUartError(msg)


def _read_ft230x_eeprom_word(
    libusb: "_LibusbApi",
    handle: "_Pointer[_LibusbDeviceHandle]",
    word_index: int,
) -> tuple[int, int]:
    buf = (ctypes.c_ubyte * _FTDI_EEPROM_WORD_BYTES)()
    transferred = _check(
        "libusb_control_transfer",
        libusb.libusb_control_transfer(
            handle,
            _FTDI_VENDOR_IN,
            _FTDI_SIO_READ_EEPROM,
            0,
            word_index,
            buf,
            _FTDI_EEPROM_WORD_BYTES,
            _FTDI_CTRL_TIMEOUT_MS,
        ),
    )
    if transferred != _FTDI_EEPROM_WORD_BYTES:
        msg = (
            f"FT230X EEPROM word 0x{word_index:02X} read returned {transferred} byte(s); "
            f"expected {_FTDI_EEPROM_WORD_BYTES}"
        )
        raise DebugUartError(msg)
    return int(buf[0]), int(buf[1])


def _is_provisioned_chestnut_ft230x(
    libusb: "_LibusbApi",
    handle: "_Pointer[_LibusbDeviceHandle]",
) -> bool:
    _, byte_0x1b = _read_ft230x_eeprom_word(libusb, handle, _FTDI_EEPROM_WORD_0D)
    byte_0x1c, _ = _read_ft230x_eeprom_word(libusb, handle, _FTDI_EEPROM_WORD_0E)
    return byte_0x1b == _FTDI_CBUS_GPIO_MODE and byte_0x1c == _FTDI_CBUS_GPIO_MODE


def _set_ft230x_bitmode(
    libusb: "_LibusbApi",
    handle: "_Pointer[_LibusbDeviceHandle]",
    value: int,
) -> None:
    empty = (ctypes.c_ubyte * 0)()
    _check(
        "libusb_control_transfer",
        libusb.libusb_control_transfer(
            handle,
            _FTDI_VENDOR_OUT,
            _FTDI_SIO_SET_BITMODE,
            value,
            0,
            empty,
            0,
            _FTDI_CTRL_TIMEOUT_MS,
        ),
    )


def _pulse_ft230x_cbus2(
    libusb: "_LibusbApi",
    handle: "_Pointer[_LibusbDeviceHandle]",
    *,
    pulse_s: float,
) -> None:
    try:
        try:
            _set_ft230x_bitmode(libusb, handle, _FTDI_CBUS_ASSERT_RESET)
            time.sleep(pulse_s)
            _set_ft230x_bitmode(libusb, handle, _FTDI_CBUS_RELEASE_RESET)
            time.sleep(_FTDI_POST_RELEASE_SETTLE_S)
        except BaseException:
            with contextlib.suppress(ChestnutError):
                _set_ft230x_bitmode(libusb, handle, _FTDI_CBUS_RESTORE_UART)
            raise
        _set_ft230x_bitmode(libusb, handle, _FTDI_CBUS_RESTORE_UART)
    finally:
        libusb.libusb_close(handle)


def _probe_provisioned_ft230x_device(
    libusb: "_LibusbApi",
    device: "_Pointer[_LibusbDevice]",
) -> "_Pointer[_LibusbDeviceHandle] | None":
    descriptor = _LibusbDeviceDescriptor()
    _check(
        "libusb_get_device_descriptor",
        libusb.libusb_get_device_descriptor(device, ctypes.byref(descriptor)),
    )
    if (descriptor.idVendor, descriptor.idProduct) != FT230X_USB_ID:
        return None
    # Open for EP0 vendor control transfers only; never set configuration or claim interface
    # so macOS AppleUSBFTDI remains attached without root privileges.
    handle = _HandlePointer()
    _check("libusb_open", libusb.libusb_open(device, ctypes.byref(handle)))
    try:
        is_provisioned = _is_provisioned_chestnut_ft230x(libusb, handle)
    except BaseException:
        libusb.libusb_close(handle)
        raise
    if not is_provisioned:
        libusb.libusb_close(handle)
        return None
    return handle


def _find_and_pulse_provisioned_ft230x(*, pulse_s: float) -> None:
    libusb = _load_libusb()
    context = _ContextPointer()
    _check("libusb_init", libusb.libusb_init(ctypes.byref(context)))
    try:
        devices = _DeviceListPointer()
        count = _check(
            "libusb_get_device_list",
            libusb.libusb_get_device_list(context, ctypes.byref(devices)),
        )
        provisioned: list[_Pointer[_LibusbDeviceHandle]] = []
        try:
            for index in range(count):
                matched = _probe_provisioned_ft230x_device(libusb, devices[index])
                if matched is not None:
                    provisioned.append(matched)
            if not provisioned:
                msg = (
                    "No provisioned Chestnut FT230X debug UART bridge (0x0403:0x6015 with "
                    "CBUS1=GPIO and CBUS2=GPIO) discovered"
                )
                raise DebugUartError(msg)
            if len(provisioned) > 1:
                msg = (
                    f"Discovered {len(provisioned)} provisioned Chestnut FT230X devices; "
                    "refusing ambiguous CBUS2 reset"
                )
                raise DebugUartError(msg)
            target = provisioned.pop()
            _pulse_ft230x_cbus2(libusb, target, pulse_s=pulse_s)
        finally:
            for open_handle in provisioned:
                libusb.libusb_close(open_handle)
            libusb.libusb_free_device_list(devices, 1)
    finally:
        libusb.libusb_exit(context)


def reset_chestnut_bridge(
    *,
    pulse_s: float = 0.25,
    wait_timeout_s: float = 10.0,
) -> "UsbDeviceInfo":
    _validate_reset_args(pulse_s, wait_timeout_s)
    _find_and_pulse_provisioned_ft230x(pulse_s=pulse_s)
    time.sleep(_BRIDGE_DISCONNECT_SETTLE_S)
    deadline = time.monotonic() + wait_timeout_s
    while True:
        try:
            discovered = discover_usb_devices()
        except LibUsbError:
            discovered = ()
        for device in discovered:
            if (device.vendor_id, device.product_id) in CHESTNUT_USB_IDS:
                return device
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            break
        time.sleep(min(_BRIDGE_POLL_INTERVAL_S, remaining))
    msg = f"Timed out after {wait_timeout_s:.2f}s waiting for Chestnut USB bridge to re-enumerate"
    raise DebugUartError(msg)


__all__ = [
    "DARWIN_IOSSIOSPEED",
    "DEBUG_UART_BAUD_RATE",
    "FT230X_USB_ID",
    "DebugUartError",
    "discover_debug_uarts",
    "read_debug_uart_snapshot",
    "reset_chestnut_bridge",
]
