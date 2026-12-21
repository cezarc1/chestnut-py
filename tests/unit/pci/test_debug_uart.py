import ctypes
import os
import struct
import termios
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from chestnut_pci.debug_uart import (
    DARWIN_IOSSIOSPEED,
    DEBUG_UART_BAUD_RATE,
    FT230X_USB_ID,
    DebugUartError,
    discover_debug_uarts,
    read_debug_uart_snapshot,
    reset_chestnut_bridge,
)
from chestnut_pci.errors import ChestnutError
from chestnut_pci.usb import (
    LibUsbError,
    UsbDeviceInfo,
    _ContextPointer,
    _DeviceListPointer,
    _DevicePointer,
    _HandlePointer,
    _LibusbContext,
    _LibusbDevice,
    _LibusbDeviceDescriptor,
    _LibusbDeviceHandle,
)

if TYPE_CHECKING:
    from ctypes import _CArgObject, _Pointer

_EXPECTED_BRIDGE = UsbDeviceInfo(
    vendor_id=0xADD1,
    product_id=0x0001,
    bus_number=1,
    device_address=4,
    product="Chestnut ASM2464PD",
    serial_number="1a2b3c4d",
    port_path=(1, 2),
)


@dataclass(frozen=True, slots=True)
class _Ft230xSpec:
    vendor_id: int = 0x0403
    product_id: int = 0x6015
    word_0d: tuple[int, int] = (0x05, 0x08)
    word_0e: tuple[int, int] = (0x08, 0x00)


class _Ft230xFakeLibusb:
    def __init__(
        self,
        specs: tuple[_Ft230xSpec, ...],
        *,
        fail_bitmode_value: int | None = None,
    ) -> None:
        self.specs = specs
        self.fail_bitmode_value = fail_bitmode_value
        self.calls: list[str] = []
        self.opened_ids: list[tuple[int, int]] = []
        self.eeprom_reads: list[int] = []
        self.bitmode_writes: list[int] = []

        self._context = _ContextPointer(_LibusbContext())
        self._device_buffers = tuple((ctypes.c_ubyte * 4)() for _ in specs)
        self._devices = tuple(ctypes.cast(buf, _DevicePointer) for buf in self._device_buffers)
        self._specs_by_device = {
            ctypes.addressof(device.contents): spec
            for device, spec in zip(self._devices, specs, strict=True)
        }
        self._handle_buffers: list[ctypes.Array[ctypes.c_ubyte]] = []
        self._specs_by_handle: dict[int, _Ft230xSpec] = {}
        self._open_handles: set[int] = set()
        self._device_list = (_DevicePointer * (len(specs) + 1))(*self._devices)

    @property
    def open_handle_count(self) -> int:
        return len(self._open_handles)

    def libusb_init(self, context: "_CArgObject") -> int:
        self.calls.append("libusb_init")
        out = ctypes.cast(context, ctypes.POINTER(_ContextPointer))
        out[0] = self._context
        return 0

    def libusb_exit(self, context: "_Pointer[_LibusbContext]") -> None:
        assert bool(context)
        assert not self._open_handles, "leaked open FT230X handle before libusb_exit"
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
        return len(self.specs)

    def libusb_free_device_list(
        self,
        devices: "_Pointer[_Pointer[_LibusbDevice]]",
        unref_devices: int,
    ) -> None:
        assert bool(devices)
        assert unref_devices == 1
        self.calls.append("libusb_free_device_list")

    def libusb_get_device_descriptor(
        self,
        device: "_Pointer[_LibusbDevice]",
        descriptor: "_CArgObject",
    ) -> int:
        self.calls.append("libusb_get_device_descriptor")
        spec = self._specs_by_device[ctypes.addressof(device.contents)]
        out = ctypes.cast(descriptor, ctypes.POINTER(_LibusbDeviceDescriptor))
        out.contents.idVendor = spec.vendor_id
        out.contents.idProduct = spec.product_id
        return 0

    def libusb_open(self, device: "_Pointer[_LibusbDevice]", handle: "_CArgObject") -> int:
        self.calls.append("libusb_open")
        spec = self._specs_by_device[ctypes.addressof(device.contents)]
        raw_buf = (ctypes.c_ubyte * 4)()
        self._handle_buffers.append(raw_buf)
        opened = ctypes.cast(raw_buf, _HandlePointer)
        addr = ctypes.addressof(opened.contents)
        self._specs_by_handle[addr] = spec
        self._open_handles.add(addr)
        self.opened_ids.append((spec.vendor_id, spec.product_id))
        out = ctypes.cast(handle, ctypes.POINTER(_HandlePointer))
        out[0] = opened
        return 0

    def libusb_close(self, handle: "_Pointer[_LibusbDeviceHandle]") -> None:
        addr = ctypes.addressof(handle.contents)
        assert addr in self._open_handles
        self._open_handles.remove(addr)
        self.calls.append("libusb_close")

    def libusb_set_configuration(
        self,
        handle: "_Pointer[_LibusbDeviceHandle]",
        configuration: int,
    ) -> int:
        msg = f"FT230X reset must never call libusb_set_configuration({handle}, {configuration})"
        raise AssertionError(msg)

    def libusb_claim_interface(
        self,
        handle: "_Pointer[_LibusbDeviceHandle]",
        interface_number: int,
    ) -> int:
        msg = f"FT230X reset must never call libusb_claim_interface({handle}, {interface_number})"
        raise AssertionError(msg)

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
        addr = ctypes.addressof(handle.contents)
        assert addr in self._open_handles
        assert timeout == 1000
        spec = self._specs_by_handle[addr]

        if request_type == 0xC0 and request == 0x90:
            assert value == 0
            assert length == 2
            self.eeprom_reads.append(index)
            word = spec.word_0d if index == 0x0D else spec.word_0e
            assert index in (0x0D, 0x0E)
            data[0] = word[0]
            data[1] = word[1]
            return 2

        if request_type == 0x40 and request == 0x0B:
            assert index == 0
            assert length == 0
            # Verify CBUS1 (bit 1 of data nibble -> 0x02) is never driven high (bootloader strap).
            if (value >> 8) == 0x20:
                assert (value & 0x02) == 0, "CBUS1 must remain 0 for normal SPI boot"
            self.bitmode_writes.append(value)
            if self.fail_bitmode_value == value:
                return -9
            return 0

        msg = f"Unexpected FT230X control request (0x{request_type:02X}, 0x{request:02X})"
        raise AssertionError(msg)


@dataclass
class _FakeDarwinUartEnv:
    port: Path
    read_chunks: list[bytes | BaseException]
    fake_fd: int = 42
    fail_ioctl: bool = False
    events: list[str] = field(default_factory=list)
    open_fds: set[int] = field(default_factory=set)

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("chestnut_pci.debug_uart.sys.platform", "darwin")
        monkeypatch.setattr("chestnut_pci.debug_uart.discover_debug_uarts", lambda: (self.port,))
        monkeypatch.setattr("chestnut_pci.debug_uart.os.open", self.os_open)
        monkeypatch.setattr("chestnut_pci.debug_uart.os.close", self.os_close)
        monkeypatch.setattr("chestnut_pci.debug_uart.os.read", self.os_read)
        monkeypatch.setattr("chestnut_pci.debug_uart.termios.tcgetattr", self.tcgetattr)
        monkeypatch.setattr("chestnut_pci.debug_uart.termios.tcsetattr", self.tcsetattr)
        monkeypatch.setattr("chestnut_pci.debug_uart.termios.tcflush", self.tcflush)
        monkeypatch.setattr("chestnut_pci.debug_uart.fcntl.ioctl", self.ioctl)
        monkeypatch.setattr("chestnut_pci.debug_uart.select.select", self.select)

    def os_open(self, path: Path, flags: int) -> int:
        assert path == self.port
        assert flags == (os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK)
        self.open_fds.add(self.fake_fd)
        self.events.append("open")
        return self.fake_fd

    def os_close(self, fd: int) -> None:
        assert fd in self.open_fds
        self.open_fds.remove(fd)
        self.events.append("close")

    def tcgetattr(self, fd: int) -> list[int | list[bytes | int]]:
        assert fd == self.fake_fd
        cc: list[bytes | int] = [0] * 20
        cc[termios.VMIN] = 1
        cc[termios.VTIME] = 5
        return [0xFF, 0xFF, termios.HUPCL, 0xFF, termios.B9600, termios.B9600, cc]

    def tcsetattr(
        self,
        fd: int,
        when: int,
        attrs: list[int | list[bytes | int]],
    ) -> None:
        assert fd == self.fake_fd
        assert when == termios.TCSANOW
        expected_cflag = (termios.CLOCAL | termios.CREAD | termios.CS8) & ~termios.HUPCL
        assert attrs[:6] == [0, 0, expected_cflag, 0, termios.B230400, termios.B230400]
        cc = attrs[6]
        assert isinstance(cc, list)
        assert cc[termios.VMIN] == 0
        assert cc[termios.VTIME] == 0
        self.events.append("tcsetattr")

    def ioctl(self, fd: int, request: int, payload: bytes) -> bytes:
        assert fd == self.fake_fd
        assert request == DARWIN_IOSSIOSPEED
        assert payload == struct.pack("<Q", 921_600)
        assert len(payload) == 8
        if self.fail_ioctl:
            msg = "ENOTTY"
            raise OSError(msg)
        self.events.append("ioctl")
        return payload

    def tcflush(self, fd: int, queue: int) -> None:
        assert fd == self.fake_fd
        assert queue == termios.TCIFLUSH
        self.events.append("tcflush")

    def select(
        self,
        rlist: list[int],
        wlist: list[int],
        xlist: list[int],
        timeout: float,
    ) -> tuple[list[int], list[int], list[int]]:
        assert (rlist, wlist, xlist) == ([self.fake_fd], [], [])
        assert timeout >= 0.0
        return ([self.fake_fd], [], []) if self.read_chunks else ([], [], [])

    def os_read(self, fd: int, nbytes: int) -> bytes:
        assert fd == self.fake_fd
        assert nbytes > 0
        item = self.read_chunks.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item[:nbytes]


def test_constants_and_discover_debug_uarts_sorting_and_missing_dir(tmp_path: Path) -> None:
    assert DARWIN_IOSSIOSPEED == 0x80085402
    assert DEBUG_UART_BAUD_RATE == 921_600
    assert FT230X_USB_ID == (0x0403, 0x6015)
    assert issubclass(DebugUartError, ChestnutError)

    assert discover_debug_uarts(dev_dir=tmp_path / "missing") == ()

    (tmp_path / "cu.usbserial-B20").write_text("", encoding="utf-8")
    (tmp_path / "cu.usbserial-A01").write_text("", encoding="utf-8")
    (tmp_path / "tty.usbserial-A01").write_text("", encoding="utf-8")
    (tmp_path / "cu.Bluetooth-Incoming-Port").write_text("", encoding="utf-8")

    assert discover_debug_uarts(dev_dir=tmp_path) == (
        tmp_path / "cu.usbserial-A01",
        tmp_path / "cu.usbserial-B20",
    )


def test_read_debug_uart_snapshot_validation_and_port_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("chestnut_pci.debug_uart.sys.platform", "linux")
    with pytest.raises(DebugUartError, match="darwin"):
        read_debug_uart_snapshot(Path("/dev/cu.usbserial-0"))

    monkeypatch.setattr("chestnut_pci.debug_uart.sys.platform", "darwin")
    for bad_duration in (-0.01, True, float("nan"), float("inf")):
        with pytest.raises(DebugUartError, match="duration_s"):
            read_debug_uart_snapshot(Path("/dev/cu.usbserial-0"), duration_s=bad_duration)
    for bad_max in (0, -8, True):
        with pytest.raises(DebugUartError, match="max_bytes"):
            read_debug_uart_snapshot(Path("/dev/cu.usbserial-0"), max_bytes=bad_max)

    def _forbid_open(*_args: object) -> int:
        msg = "os.open must not run when port discovery fails"
        raise AssertionError(msg)

    monkeypatch.setattr("chestnut_pci.debug_uart.os.open", _forbid_open)
    monkeypatch.setattr("chestnut_pci.debug_uart.discover_debug_uarts", lambda: ())
    with pytest.raises(DebugUartError, match="No Chestnut debug UART"):
        read_debug_uart_snapshot()

    monkeypatch.setattr(
        "chestnut_pci.debug_uart.discover_debug_uarts",
        lambda: (Path("/dev/cu.usbserial-1"), Path("/dev/cu.usbserial-2")),
    )
    with pytest.raises(DebugUartError, match="Multiple debug UART"):
        read_debug_uart_snapshot()


def test_read_debug_uart_snapshot_configures_raw_8n1_921600_ioctl_flushes_and_closes_fd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    port = Path("/dev/cu.usbserial-AB0CDEFG")
    env = _FakeDarwinUartEnv(
        port=port,
        read_chunks=[
            b"ASM2464 boot\r\n",
            BlockingIOError(),
            b"LTSSM=0x78 \xff",
            b"EXTRA_IGNORED",
        ],
    )
    env.install(monkeypatch)

    max_len = len(b"ASM2464 boot\r\nLTSSM=0x78 \xff")
    text = read_debug_uart_snapshot(duration_s=0.05, max_bytes=max_len, flush_stale_rx=True)
    assert text == "ASM2464 boot\r\nLTSSM=0x78 \ufffd"
    assert not env.open_fds
    assert env.events == ["open", "tcsetattr", "ioctl", "tcflush", "close"]

    # flush_stale_rx=False skips tcflush; ioctl failure still closes fd and raises DebugUartError.
    env.events.clear()
    env.read_chunks = [b""]
    assert read_debug_uart_snapshot(port, duration_s=0.0, flush_stale_rx=False) == ""
    assert env.events == ["open", "tcsetattr", "ioctl", "close"]

    env.fail_ioctl = True
    with pytest.raises(DebugUartError, match="921600"):
        read_debug_uart_snapshot(port)
    assert not env.open_fds


def test_reset_chestnut_bridge_filters_eeprom_pulses_cbus2_with_cbus1_low_and_polls_reenumeration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timeline: list[tuple[str, float | int]] = []

    def _record_sleep(seconds: float) -> None:
        timeline.append(("sleep", round(seconds, 3)))

    monkeypatch.setattr("chestnut_pci.debug_uart.time.sleep", _record_sleep)

    # Mixed USB bus: unrelated device, unprovisioned FT230X, and 1 provisioned Chestnut FT230X.
    fake = _Ft230xFakeLibusb(
        (
            _Ft230xSpec(vendor_id=0x05AC, product_id=0x8104),
            _Ft230xSpec(word_0d=(0x00, 0x00), word_0e=(0x00, 0x00)),
            _Ft230xSpec(word_0d=(0x05, 0x08), word_0e=(0x08, 0x01)),
        )
    )
    poll_outcomes: list[tuple[UsbDeviceInfo, ...] | Exception] = [
        LibUsbError("libusb_open", -4),
        (),
        (_EXPECTED_BRIDGE,),
    ]

    def _fake_discover() -> tuple[UsbDeviceInfo, ...]:
        timeline.append(("discover", len(poll_outcomes)))
        outcome = poll_outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr("chestnut_pci.debug_uart._load_libusb", lambda: fake)
    monkeypatch.setattr("chestnut_pci.debug_uart.discover_usb_devices", _fake_discover)

    original_ctrl = fake.libusb_control_transfer

    def _tracked_ctrl(  # noqa: PLR0913, PLR0917
        handle: "_Pointer[_LibusbDeviceHandle]",
        request_type: int,
        request: int,
        value: int,
        index: int,
        data: ctypes.Array[ctypes.c_ubyte],
        length: int,
        timeout: int,
    ) -> int:
        rc = original_ctrl(handle, request_type, request, value, index, data, length, timeout)
        if request == 0x0B:
            timeline.append(("bitmode", value))
        return rc

    monkeypatch.setattr(fake, "libusb_control_transfer", _tracked_ctrl)

    recovered = reset_chestnut_bridge(pulse_s=0.3, wait_timeout_s=2.0)
    assert recovered == _EXPECTED_BRIDGE
    assert fake.opened_ids == [(0x0403, 0x6015), (0x0403, 0x6015)]
    assert fake.open_handle_count == 0
    assert fake.bitmode_writes == [0x2064, 0x2060, 0x0000]
    assert timeline == [
        ("bitmode", 0x2064),
        ("sleep", 0.3),
        ("bitmode", 0x2060),
        ("sleep", 0.05),
        ("bitmode", 0x0000),
        ("sleep", 0.2),
        ("discover", 3),
        ("sleep", 0.1),
        ("discover", 2),
        ("sleep", 0.1),
        ("discover", 1),
    ]


def test_reset_chestnut_bridge_rejects_invalid_args_ambiguous_devices_and_restores_uart_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("chestnut_pci.debug_uart.time.sleep", lambda _: None)
    for bad_pulse in (0.0, -0.1, True, float("nan")):
        with pytest.raises(DebugUartError, match="pulse_s"):
            reset_chestnut_bridge(pulse_s=bad_pulse)
    for bad_wait in (-0.1, True, float("inf")):
        with pytest.raises(DebugUartError, match="wait_timeout_s"):
            reset_chestnut_bridge(wait_timeout_s=bad_wait)

    # Zero or >1 provisioned FT230X devices fail closed with zero bitmode toggles.
    for bad_specs in (
        (_Ft230xSpec(word_0d=(0x00, 0x00), word_0e=(0x08, 0x00)),),
        (
            _Ft230xSpec(word_0d=(0x00, 0x08), word_0e=(0x08, 0x00)),
            _Ft230xSpec(word_0d=(0x00, 0x08), word_0e=(0x08, 0x00)),
        ),
    ):
        ambiguous_fake = _Ft230xFakeLibusb(bad_specs)
        monkeypatch.setattr("chestnut_pci.debug_uart._load_libusb", lambda f=ambiguous_fake: f)
        with pytest.raises(DebugUartError):
            reset_chestnut_bridge()
        assert ambiguous_fake.bitmode_writes == []
        assert ambiguous_fake.open_handle_count == 0
        assert ambiguous_fake.calls[-2:] == ["libusb_free_device_list", "libusb_exit"]

    # Mid-pulse 0x2060 failure still restores 0x0000 UART mode and closes handle.
    fail_release = _Ft230xFakeLibusb((_Ft230xSpec(),), fail_bitmode_value=0x2060)
    monkeypatch.setattr("chestnut_pci.debug_uart._load_libusb", lambda: fail_release)
    with pytest.raises(LibUsbError) as pulse_err:
        reset_chestnut_bridge()
    assert pulse_err.value.code == -9
    assert fail_release.bitmode_writes == [0x2064, 0x2060, 0x0000]
    assert fail_release.open_handle_count == 0

    # Re-enumeration polling timeout raises DebugUartError.
    clock = [50.0]

    def _advancing_clock() -> float:
        clock[0] += 0.15
        return clock[0]

    timeout_fake = _Ft230xFakeLibusb((_Ft230xSpec(),))
    monkeypatch.setattr("chestnut_pci.debug_uart._load_libusb", lambda: timeout_fake)
    monkeypatch.setattr("chestnut_pci.debug_uart.time.monotonic", _advancing_clock)
    monkeypatch.setattr("chestnut_pci.debug_uart.discover_usb_devices", lambda: ())
    with pytest.raises(DebugUartError, match="Timed out"):
        reset_chestnut_bridge(wait_timeout_s=0.25)
