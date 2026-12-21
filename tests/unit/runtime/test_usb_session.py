import ctypes
import struct
import traceback
from dataclasses import FrozenInstanceError, dataclass
from typing import TYPE_CHECKING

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
from chestnut_pci.usb_session import CARD_SEATED_ADVICE
from chestnut_runtime import (
    ASM24_CQ_DMA_BASE,
    ASM24_D2H_CHUNK_SIZE,
    ASM24_FENCE_XDATA_ADDR,
    ASM24_H2D_CHUNK_SIZE,
    ASM24_SRAM_HALF_SIZE,
    ASM24_SYS_DMA_BASE,
    Asm24BulkDma,
    LibUsbError,
    PciConfigError,
    PcieCompletionError,
    PcieLinkError,
    PcieRequestError,
    PciIdentity,
    UsbDeviceInfo,
    UsbDeviceNotFoundError,
    UsbSessionClosedError,
    UsbTransferError,
    asm24_sentinel,
    open_usb_session,
    plan_asm24_d2h_chunks,
    plan_asm24_h2d_chunks,
)

if TYPE_CHECKING:
    from ctypes import _CArgObject, _Pointer

ERROR_CODE = -6
CONTROL_OUT = 0x40
CONTROL_IN = 0xC0
XDATA_READ = 0xE4
PCIE_REQUEST = 0xF0
PCIE_ATTEMPTS = 11
RETURN_STATUS = 0x42
LINK_DOWN = 0x10
SELECTED = UsbDeviceInfo(
    vendor_id=0xADD1,
    product_id=0x0001,
    bus_number=2,
    device_address=7,
    product="Chestnut adapter",
)


@dataclass(frozen=True, slots=True)
class _DeviceSpec:
    bus_number: int
    device_address: int


class _FakeLibusb:
    def __init__(
        self,
        *,
        fail_operation: str | None = None,
        ltssm_states: tuple[int, ...] = (0x78, 0x78),
        f0_responses: tuple[bytes, ...] = (struct.pack("<I4B", 0xABCD1234, 0, 0, 0, 0),),
        short_request: int | None = None,
    ) -> None:
        self.fail_operation = fail_operation
        self.ltssm_states = ltssm_states
        self.f0_responses = f0_responses
        self.short_request = short_request
        self.calls: list[str] = []
        self.opened: list[tuple[int, int]] = []
        self.released: list[int] = []
        self.control_calls: list[tuple[int, int, int, int, bytes, int]] = []
        self._ltssm_index = 0
        self._f0_index = 0
        self._context = _ContextPointer(_LibusbContext())
        specs = (_DeviceSpec(1, 3), _DeviceSpec(2, 7), _DeviceSpec(2, 8))
        self._specs = specs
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
        return len(self._specs)

    def libusb_free_device_list(
        self,
        devices: "_Pointer[_Pointer[_LibusbDevice]]",
        unref_devices: int,
    ) -> None:
        assert devices
        assert unref_devices == 1
        self.calls.append("libusb_free_device_list")

    def _spec_for_device(self, device: "_Pointer[_LibusbDevice]") -> _DeviceSpec:
        return self._specs_by_device[ctypes.addressof(device.contents)]

    def libusb_get_bus_number(self, device: "_Pointer[_LibusbDevice]") -> int:
        return self._spec_for_device(device).bus_number

    def libusb_get_device_address(self, device: "_Pointer[_LibusbDevice]") -> int:
        return self._spec_for_device(device).device_address

    def libusb_open(self, device: "_Pointer[_LibusbDevice]", handle: "_CArgObject") -> int:
        if (result := self._failure("libusb_open")) < 0:
            return result
        spec = self._spec_for_device(device)
        opened_handle = _HandlePointer(_LibusbDeviceHandle())
        self._specs_by_handle[ctypes.addressof(opened_handle.contents)] = spec
        output = ctypes.cast(handle, ctypes.POINTER(_HandlePointer))
        output[0] = opened_handle
        self.opened.append((spec.bus_number, spec.device_address))
        return result

    def libusb_close(self, handle: "_Pointer[_LibusbDeviceHandle]") -> None:
        assert ctypes.addressof(handle.contents) in self._specs_by_handle
        self.calls.append("libusb_close")

    def libusb_set_configuration(
        self,
        handle: "_Pointer[_LibusbDeviceHandle]",
        configuration: int,
    ) -> int:
        assert handle
        assert configuration == 1
        return self._failure("libusb_set_configuration")

    def libusb_claim_interface(
        self,
        handle: "_Pointer[_LibusbDeviceHandle]",
        interface_number: int,
    ) -> int:
        assert handle
        assert interface_number == 0
        return self._failure("libusb_claim_interface")

    def libusb_release_interface(
        self,
        handle: "_Pointer[_LibusbDeviceHandle]",
        interface_number: int,
    ) -> int:
        assert handle
        result = self._failure("libusb_release_interface")
        if result == 0:
            self.released.append(interface_number)
        return result

    def libusb_set_interface_alt_setting(
        self,
        handle: "_Pointer[_LibusbDeviceHandle]",
        interface_number: int,
        alternate_setting: int,
    ) -> int:
        assert handle
        assert interface_number == 0
        assert alternate_setting == 0
        return self._failure("libusb_set_interface_alt_setting")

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
        if (result := self._failure("libusb_control_transfer")) < 0:
            return result
        payload = bytes(data[:length])
        self.control_calls.append((request_type, request, value, index, payload, timeout))
        if request == self.short_request:
            return max(0, length - 1)
        if request_type == CONTROL_IN and request == XDATA_READ:
            state = self.ltssm_states[min(self._ltssm_index, len(self.ltssm_states) - 1)]
            self._ltssm_index += 1
            data[0] = state
        elif request_type == CONTROL_IN and request == PCIE_REQUEST:
            response = self.f0_responses[min(self._f0_index, len(self.f0_responses) - 1)]
            self._f0_index += 1
            assert len(response) == length
            ctypes.memmove(data, response, length)
        return length


def _use_fake(monkeypatch: pytest.MonkeyPatch, fake: _FakeLibusb) -> None:
    monkeypatch.setattr("chestnut_pci.usb_session._load_libusb", lambda: fake)


def _requests(fake: _FakeLibusb, request: int) -> list[tuple[int, int, int, int, bytes, int]]:
    return [call for call in fake.control_calls if call[1] == request]


def test_open_selects_location_and_owns_resources_until_idempotent_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeLibusb()
    _use_fake(monkeypatch, fake)

    session = open_usb_session(SELECTED)

    assert session.device_info is SELECTED
    assert fake.opened == [(2, 7)]
    assert fake.calls[:6] == [
        "libusb_init",
        "libusb_get_device_list",
        "libusb_open",
        "libusb_set_configuration",
        "libusb_claim_interface",
        "libusb_set_interface_alt_setting",
    ]
    assert fake.calls[-1] != "libusb_free_device_list"

    session.close()
    session.close()

    assert fake.released == [0]
    assert fake.calls[-4:] == [
        "libusb_release_interface",
        "libusb_close",
        "libusb_free_device_list",
        "libusb_exit",
    ]
    assert fake.calls.count("libusb_close") == 1


@pytest.mark.parametrize(
    ("ltssm_states", "expected_power_calls"),
    [((0x78, 0x78), 0), ((0x00, 0x78), 1)],
)
def test_link_verification_powers_pcie_only_when_needed(
    monkeypatch: pytest.MonkeyPatch,
    ltssm_states: tuple[int, ...],
    expected_power_calls: int,
) -> None:
    fake = _FakeLibusb(ltssm_states=ltssm_states)
    _use_fake(monkeypatch, fake)
    session = open_usb_session(SELECTED)

    session.verify_link()

    power_calls = _requests(fake, 0xF3)
    assert len(power_calls) == expected_power_calls
    if power_calls:
        assert power_calls[0] == (0x40, 0xF3, 1, 0, b"", 10000)
    assert [call[2] for call in _requests(fake, 0xE4)] == [0xB450, 0xB450]
    session.close()


def test_pcie_identity_read_uses_config_sequence_and_returns_frozen_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeLibusb()
    _use_fake(monkeypatch, fake)
    session = open_usb_session(SELECTED)

    identity = session.read_identity()

    assert identity == PciIdentity(vendor_id=0x1234, device_id=0xABCD)
    assert (identity.revision_id, identity.class_code) == (0, 0)
    full_id = PciIdentity(vendor_id=0x10DE, device_id=0x2684, revision_id=0xA1, class_code=0x030201)
    assert (full_id.base_class, full_id.subclass, full_id.prog_if) == (0x03, 0x02, 0x01)
    assert not hasattr(identity, "__dict__")
    with pytest.raises(FrozenInstanceError):
        setattr(identity, "vendor_id", 0)  # noqa: B010 - verify runtime immutability
    f0_writes = [call for call in _requests(fake, 0xF0) if call[0] == CONTROL_OUT]
    assert f0_writes == [
        (
            0x40,
            0xF0,
            0x0F05,
            0,
            struct.pack("<III", 0x04000000, 0, 0),
            5000,
        ),
    ]
    session.close()


def test_wrong_location_never_opens_an_adapter_and_releases_discovery_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeLibusb()
    _use_fake(monkeypatch, fake)
    missing = UsbDeviceInfo(0xADD1, 0x0001, 9, 9, "missing")

    with pytest.raises(UsbDeviceNotFoundError) as caught:
        open_usb_session(missing)

    assert caught.value.device_info is missing
    assert fake.opened == []
    assert fake.calls[-2:] == ["libusb_free_device_list", "libusb_exit"]


@pytest.mark.parametrize("completion_status", [0b001, 0b010, 0b100, 0b111])
def test_pcie_completion_errors_are_typed(
    monkeypatch: pytest.MonkeyPatch,
    completion_status: int,
) -> None:
    response = struct.pack("<I4B", 0xABCD1234, completion_status << 5, 0, 0, 0)
    fake = _FakeLibusb(f0_responses=(response,))
    _use_fake(monkeypatch, fake)
    session = open_usb_session(SELECTED)

    with pytest.raises(PcieCompletionError) as caught:
        session.read_identity()

    assert caught.value.completion_status == completion_status
    session.close()


def test_pcie_return_status_is_retried_then_raises_typed_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = struct.pack("<I4B", 0, 0, 0, 0, RETURN_STATUS)
    fake = _FakeLibusb(f0_responses=(response,))
    _use_fake(monkeypatch, fake)
    monkeypatch.setattr("chestnut_pci.usb_session.time.sleep", lambda _: None)
    session = open_usb_session(SELECTED)

    with pytest.raises(PcieRequestError) as caught:
        session.read_identity()

    assert caught.value.return_status == RETURN_STATUS
    f0_writes = [call for call in _requests(fake, PCIE_REQUEST) if call[0] == CONTROL_OUT]
    assert len(f0_writes) == PCIE_ATTEMPTS
    session.close()


def test_link_that_does_not_reach_ready_state_raises_typed_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeLibusb(ltssm_states=(0x00, LINK_DOWN))
    _use_fake(monkeypatch, fake)
    session = open_usb_session(SELECTED)

    with pytest.raises(PcieLinkError) as caught:
        session.read_identity()

    assert caught.value.ltssm == LINK_DOWN
    # The advice rides along as a note: a traceback shows it, the message stays the reading.
    assert str(caught.value) == f"PCIe link not up (LTSSM=0x{LINK_DOWN:02X})"
    assert caught.value.__notes__ == [CARD_SEATED_ADVICE]
    assert CARD_SEATED_ADVICE in "".join(traceback.format_exception(caught.value))
    assert _requests(fake, 0xF0) == []
    session.close()


def test_operations_after_close_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeLibusb()
    _use_fake(monkeypatch, fake)
    session = open_usb_session(SELECTED)
    session.close()
    transfer_count = len(fake.control_calls)

    with pytest.raises(UsbSessionClosedError):
        session.verify_link()
    with pytest.raises(UsbSessionClosedError):
        session.read_identity()
    with pytest.raises(UsbSessionClosedError):
        session.pcie_mem_read_into(0, bytearray(4))
    with pytest.raises(UsbSessionClosedError):
        session.sram_write(b"abcd")
    with pytest.raises(UsbSessionClosedError):
        session.sram_read(4)
    with pytest.raises(UsbSessionClosedError):
        session.xdata_read(ASM24_FENCE_XDATA_ADDR, 1)
    with pytest.raises(UsbSessionClosedError):
        session.xdata_write(ASM24_FENCE_XDATA_ADDR, b"\x00")
    with pytest.raises(UsbSessionClosedError):
        session.sram_stream_write(
            b"abcd",
            plan_asm24_h2d_chunks(4),
            on_armed=lambda: None,
        )
    with pytest.raises(UsbSessionClosedError):
        session.sram_stream_read_into(
            bytearray(4),
            plan_asm24_d2h_chunks(4),
            on_armed=lambda: None,
            release_chunk=lambda _: None,
        )
    with pytest.raises(UsbSessionClosedError), session:
        pass

    assert len(fake.control_calls) == transfer_count
    assert (
        ASM24_SYS_DMA_BASE,
        ASM24_CQ_DMA_BASE,
        ASM24_SRAM_HALF_SIZE,
        ASM24_H2D_CHUNK_SIZE,
        ASM24_D2H_CHUNK_SIZE,
        asm24_sentinel(1),
    ) == (0x820000, 0x822000, 0x40000, 0x3FE00, 0x7FC00, 0x51000001)
    assert isinstance(session, Asm24BulkDma)


@pytest.mark.parametrize(
    ("operation", "expected_cleanup"),
    [
        ("libusb_init", (0, 0, 0, 0)),
        ("libusb_get_device_list", (0, 0, 0, 1)),
        ("libusb_open", (0, 0, 1, 1)),
        ("libusb_set_configuration", (0, 1, 1, 1)),
        ("libusb_claim_interface", (0, 1, 1, 1)),
        ("libusb_set_interface_alt_setting", (1, 1, 1, 1)),
    ],
)
def test_partial_open_failure_releases_every_acquired_resource(
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    expected_cleanup: tuple[int, int, int, int],
) -> None:
    fake = _FakeLibusb(fail_operation=operation)
    _use_fake(monkeypatch, fake)

    with pytest.raises(LibUsbError) as caught:
        open_usb_session(SELECTED)

    release_calls, close_calls, free_calls, exit_calls = expected_cleanup
    assert caught.value.operation == operation
    assert caught.value.code == ERROR_CODE
    assert fake.calls.count("libusb_release_interface") == release_calls
    assert fake.calls.count("libusb_close") == close_calls
    assert fake.calls.count("libusb_free_device_list") == free_calls
    assert fake.calls.count("libusb_exit") == exit_calls


def test_close_releases_remaining_resources_when_interface_release_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeLibusb(fail_operation="libusb_release_interface")
    _use_fake(monkeypatch, fake)
    session = open_usb_session(SELECTED)

    with pytest.raises(LibUsbError) as caught:
        session.close()
    session.close()

    assert caught.value.operation == "libusb_release_interface"
    assert fake.calls[-3:] == ["libusb_close", "libusb_free_device_list", "libusb_exit"]
    assert fake.calls.count("libusb_close") == 1


def test_short_control_read_raises_typed_transfer_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeLibusb(short_request=XDATA_READ)
    _use_fake(monkeypatch, fake)
    session = open_usb_session(SELECTED)

    with pytest.raises(UsbTransferError) as caught:
        session.verify_link()

    assert caught.value.request == XDATA_READ
    assert caught.value.expected == 1
    assert caught.value.actual == 0
    session.close()


@pytest.mark.parametrize(
    ("offset", "size", "expected_value", "expected_byte_enable"),
    [(0x100, 4, 0xA1B2C3D4, 0x0F), (0x101, 1, 0xC3, 0x02), (0x102, 2, 0xA1B2, 0x0C)],
)
def test_pci_config_read_packs_bdf_and_extracts_selected_byte_lanes(
    monkeypatch: pytest.MonkeyPatch,
    offset: int,
    size: int,
    expected_value: int,
    expected_byte_enable: int,
) -> None:
    response = struct.pack("<I4B", 0xA1B2C3D4, 0, 0, 0, 0)
    fake = _FakeLibusb(f0_responses=(response,))
    _use_fake(monkeypatch, fake)
    session = open_usb_session(SELECTED)

    value = session.pci_config_read(0x12, 0x1B, 5, offset, size)

    assert value == expected_value
    address = (0x12 << 24) | (0x1B << 19) | (5 << 16) | (offset & ~0x3)
    assert _requests(fake, PCIE_REQUEST) == [
        (
            CONTROL_OUT,
            PCIE_REQUEST,
            0x05 | (expected_byte_enable << 8),
            0,
            struct.pack("<III", address, 0, 0),
            5000,
        ),
        (CONTROL_IN, PCIE_REQUEST, 0, 0, b"\0" * 8, 5000),
    ]
    session.close()


@pytest.mark.parametrize(
    ("offset", "size", "value", "expected_byte_enable", "expected_payload"),
    [
        (0x40, 4, 0x89ABCDEF, 0x0F, 0x89ABCDEF),
        (0x41, 1, 0xA5, 0x02, 0xA500),
        (0x42, 2, 0xBEEF, 0x0C, 0xBEEF0000),
    ],
)
def test_pci_config_write_packs_lanes_and_checks_completion(  # noqa: PLR0913, PLR0917
    monkeypatch: pytest.MonkeyPatch,
    offset: int,
    size: int,
    value: int,
    expected_byte_enable: int,
    expected_payload: int,
) -> None:
    fake = _FakeLibusb()
    _use_fake(monkeypatch, fake)
    session = open_usb_session(SELECTED)

    session.pci_config_write(4, 3, 2, offset, value, size)

    address = (4 << 24) | (3 << 19) | (2 << 16) | (offset & ~0x3)
    assert _requests(fake, PCIE_REQUEST) == [
        (
            CONTROL_OUT,
            PCIE_REQUEST,
            0x45 | (expected_byte_enable << 8),
            0,
            struct.pack("<III", address, 0, expected_payload),
            5000,
        ),
        (CONTROL_IN, PCIE_REQUEST, 0, 0, b"\0" * 8, 5000),
    ]
    session.close()


@pytest.mark.parametrize(
    ("bus", "device", "function", "offset", "size"),
    [
        (-1, 0, 0, 0, 4),
        (256, 0, 0, 0, 4),
        (0, -1, 0, 0, 4),
        (0, 32, 0, 0, 4),
        (0, 0, -1, 0, 4),
        (0, 0, 8, 0, 4),
        (0, 0, 0, -1, 4),
        (0, 0, 0, 4096, 4),
        (0, 0, 0, 0, 0),
        (0, 0, 0, 0, 3),
        (0, 0, 0, 0, 8),
        (0, 0, 0, 1, 4),
        (0, 0, 0, 2, 4),
        (0, 0, 0, 3, 2),
    ],
)
def test_invalid_pci_config_requests_fail_before_usb_transfers(  # noqa: PLR0913, PLR0917
    monkeypatch: pytest.MonkeyPatch,
    bus: int,
    device: int,
    function: int,
    offset: int,
    size: int,
) -> None:
    fake = _FakeLibusb()
    _use_fake(monkeypatch, fake)
    session = open_usb_session(SELECTED)

    with pytest.raises(PciConfigError):
        session.pci_config_read(bus, device, function, offset, size)

    assert _requests(fake, PCIE_REQUEST) == []
    session.close()


@pytest.mark.parametrize("value", [-1, 0x100])
def test_pci_config_write_rejects_values_outside_selected_size(
    monkeypatch: pytest.MonkeyPatch,
    value: int,
) -> None:
    fake = _FakeLibusb()
    _use_fake(monkeypatch, fake)
    session = open_usb_session(SELECTED)

    with pytest.raises(PciConfigError):
        session.pci_config_write(0, 0, 0, 0, value, size=1)

    assert _requests(fake, PCIE_REQUEST) == []
    session.close()


def test_pci_config_write_completion_error_is_not_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_status = 0b100
    response = struct.pack("<I4B", 0, completion_status << 5, 0, 0, 0)
    fake = _FakeLibusb(f0_responses=(response,))
    _use_fake(monkeypatch, fake)
    session = open_usb_session(SELECTED)

    with pytest.raises(PcieCompletionError) as caught:
        session.pci_config_write(4, 0, 0, 0x10, 0xFFFFFFFF)

    assert caught.value.completion_status == completion_status
    session.close()
