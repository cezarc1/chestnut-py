from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING, Self, assert_never

from chestnut_pci.errors import ChestnutError
from chestnut_pci.mmio import BarMemory, MmioRegion, PciBarNotFoundError
from chestnut_pci.usb_session import PciConfigError, PcieCompletionError, PciIdentity

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import TracebackType

    from chestnut_pci.telemetry import ChestnutDockTelemetry
    from chestnut_pci.usb import UsbDeviceInfo
    from chestnut_pci.usb_session import PciTransport

PCI_MEMORY_BASE = 0x10000000
PCI_PREFETCH_MEMORY_BASE = 32 << 30
MAX_PCI_BRIDGE_DEPTH = 16
PCI_DISPLAY_BASE_CLASS = 0x03

_PCI_BAR_ALIGNMENT = 2 << 20
_PCI_MAX_BUS = 0xFF
_PCI_MAX_DEVICE = 0x1F
_PCI_MAX_FUNCTION = 0x7
_PCI_MAX_DOMAIN = 0xFFFF
_PCI_MAX_U16 = 0xFFFF
_PCI_UNIMPLEMENTED_BYTE = 0xFF
_PCI_COMMAND = 0x04
_PCI_COMMAND_EXPECTED = 0x07
_PCI_CLASS_REVISION = 0x08
_PCI_HEADER_DWORD = 0x0C
_PCI_HEADER_LAYOUT_MASK = 0x7F
_PCI_HEADER_MULTIFUNCTION_BIT = 0x80
_PCI_HEADER_TYPE_ENDPOINT = 0x00
_PCI_HEADER_TYPE_BRIDGE = 0x01
_PCI_PRIMARY_BUS = 0x18
_PCI_MEMORY_WINDOW_BASE = 0x20
_PCI_MEMORY_WINDOW_LIMIT = 0x22
_PCI_PREFETCH_WINDOW_BASE = 0x24
_PCI_PREFETCH_WINDOW_LIMIT = 0x26
_PCI_PREFETCH_BASE_UPPER32 = 0x28
_PCI_PREFETCH_LIMIT_UPPER32 = 0x2C
_PCI_CAPABILITY_POINTER = 0x34
_PCI_STD_CAP_MIN = 0x40
_PCI_STD_CAP_MAX = 0xFC
_PCI_CAPABILITY_ID_PCIE = 0x10
_PCI_PCIE_LINK_CAPABILITIES_OFFSET = 0x0C
_PCI_PCIE_LINK_CONTROL_OFFSET = 0x10
_PCI_PCIE_LINK_STATUS_OFFSET = 0x12
_PCI_PCIE_LINK_STATUS_SIZE = 2
_PCIE_LINK_SPEED_MASK = 0xF
_PCIE_LINK_WIDTH_SHIFT = 4
_PCIE_LINK_WIDTH_MASK = 0x3F


class PcieLinkSpeed(IntEnum):
    """PCI Express Link Capabilities / Link Status speed code (Gen1-Gen5)."""

    UNKNOWN = 0
    GEN1 = 1
    GEN2 = 2
    GEN3 = 3
    GEN4 = 4
    GEN5 = 5

    @classmethod
    def from_pcie(cls, code: int) -> "PcieLinkSpeed":
        try:
            return cls(code)
        except ValueError:
            return cls.UNKNOWN

    @property
    def gtps(self) -> float | None:
        match self:
            case PcieLinkSpeed.UNKNOWN:
                return None
            case PcieLinkSpeed.GEN1:
                return 2.5
            case PcieLinkSpeed.GEN2:
                return 5.0
            case PcieLinkSpeed.GEN3:
                return 8.0
            case PcieLinkSpeed.GEN4:
                return 16.0
            case PcieLinkSpeed.GEN5:
                return 32.0
            case unreachable:
                assert_never(unreachable)


_PCI_ASPM_CONTROL_MASK = 0x3
_PCI_UNSUPPORTED_REQUEST = 0b001
_PCI_BAR0 = 0x10
_PCI_MEM_TYPE_64BIT = 2
_PCI_EXTENDED_CAPABILITY_START = 0x100
_PCI_EXTENDED_CAPABILITY_END = 0xFFC
_PCI_REBAR_CAPABILITY_ID = 0x0015
_PCI_REBAR_CAP_OFFSET = 0x04
_PCI_REBAR_CTRL_OFFSET = 0x08
_PCI_REBAR_ENTRY_STRIDE = 0x08
_PCI_REBAR_CTRL_SIZE_MASK = 0x3F00
# 32-bit / non-prefetchable BARs cap at 2 GiB (bit 11); 64-bit prefetchable BARs cap at 1 TiB (20).
_PCI_REBAR_USABLE_32BIT_MASK = (1 << 12) - 1
_PCI_REBAR_USABLE_64BIT_PREFETCH_MASK = (1 << 21) - 1
_PCI_BAR_COUNT = 6
_PCI_DECODE_COMMAND_MASK = 0x07
_BRIDGE_REGISTERS = (
    (_PCI_PRIMARY_BUS, 4),
    (_PCI_MEMORY_WINDOW_BASE, 2),
    (_PCI_MEMORY_WINDOW_LIMIT, 2),
    (_PCI_PREFETCH_WINDOW_BASE, 2),
    (_PCI_PREFETCH_WINDOW_LIMIT, 2),
    (_PCI_PREFETCH_BASE_UPPER32, 4),
    (_PCI_PREFETCH_LIMIT_UPPER32, 4),
    (_PCI_COMMAND, 1),
)


class PciTopologyError(PciConfigError):
    pass


class PciCapabilityError(ChestnutError):
    pass


class PciBarError(ChestnutError):
    pass


class PciRollbackError(ChestnutError):
    def __init__(
        self,
        setup_error: Exception,
        rollback_errors: tuple[Exception, ...],
    ) -> None:
        self.setup_error = setup_error
        self.rollback_errors = rollback_errors
        super().__init__(
            f"PCI setup failed ({setup_error}); "
            f"rollback had {len(rollback_errors)} failed write(s)",
        )


@dataclass(frozen=True, slots=True)
class PciBdf:
    bus: int
    device: int
    function: int
    domain: int = 0

    def __post_init__(self) -> None:
        if not 0 <= self.domain <= _PCI_MAX_DOMAIN:
            msg = f"PCI domain must be in 0..{_PCI_MAX_DOMAIN}, got {self.domain}"
            raise PciConfigError(msg)
        if not 0 <= self.bus <= _PCI_MAX_BUS:
            msg = f"PCI bus must be in 0..{_PCI_MAX_BUS}, got {self.bus}"
            raise PciConfigError(msg)
        if not 0 <= self.device <= _PCI_MAX_DEVICE:
            msg = f"PCI device must be in 0..{_PCI_MAX_DEVICE}, got {self.device}"
            raise PciConfigError(msg)
        if not 0 <= self.function <= _PCI_MAX_FUNCTION:
            msg = f"PCI function must be in 0..{_PCI_MAX_FUNCTION}, got {self.function}"
            raise PciConfigError(msg)

    # Zero-dependency chestnut-pci supports Python 3.11 without typing_extensions.override.
    def __str__(self) -> str:  # ty: ignore[missing-override-decorator]
        return f"{self.domain:04x}:{self.bus:02x}:{self.device:02x}.{self.function}"


@dataclass(frozen=True, slots=True)
class PciBarInfo:
    index: int
    base: int
    size: int
    prefetch: bool
    is_64bit: bool


@dataclass(frozen=True, slots=True)
class PciLinkHealth:
    current_speed: int
    max_speed: int
    current_width: int
    max_width: int

    @property
    def current_gtps(self) -> float | None:
        return PcieLinkSpeed.from_pcie(self.current_speed).gtps

    @property
    def max_gtps(self) -> float | None:
        return PcieLinkSpeed.from_pcie(self.max_speed).gtps

    @property
    def speed_degraded(self) -> bool:
        return self.current_speed < self.max_speed

    @property
    def width_degraded(self) -> bool:
        return self.current_width < self.max_width


@dataclass(frozen=True, slots=True)
class PciEndpoint:
    session: "PciTransport"
    bdf: PciBdf
    identity: PciIdentity
    bars: tuple[PciBarInfo, ...]
    # Bridges between the USB adapter and this function, nearest the adapter first.
    bridge_bdfs: tuple[PciBdf, ...] = ()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: "TracebackType | None",
    ) -> None:
        self.close()

    def with_session(self, session: "PciTransport") -> "PciEndpoint":
        return PciEndpoint(
            session=session,
            bdf=self.bdf,
            identity=self.identity,
            bars=self.bars,
            bridge_bdfs=self.bridge_bdfs,
        )

    def bar(self, bar_index: int) -> PciBarInfo:
        for info in self.bars:
            if info.index == bar_index:
                return info
        raise PciBarNotFoundError(bar_index)

    def bar_mmio(self, bar_index: int) -> MmioRegion:
        return MmioRegion(bar=self.bar(bar_index), session=self.session)

    def bar_memory(self, bar_index: int) -> BarMemory:
        return BarMemory(self.bar_mmio(bar_index))

    def config_read(self, offset: int, size: int = 4) -> int:
        return self.session.pci_config_read(
            self.bdf.bus,
            self.bdf.device,
            self.bdf.function,
            offset,
            size,
        )

    def config_write(self, offset: int, value: int, size: int = 4) -> None:
        self.session.pci_config_write(
            self.bdf.bus,
            self.bdf.device,
            self.bdf.function,
            offset,
            value,
            size,
        )

    def read_link_health(self) -> PciLinkHealth:
        return read_pci_link_health(self.session, self.bdf)

    def read_slot_link_health(self) -> PciLinkHealth | None:
        """Read the link of the physical slot this card sits in; None while it is down."""
        from chestnut_pci.telemetry import (  # noqa: PLC0415 - telemetry imports this module
            read_pci_slot_link_health,
        )

        return read_pci_slot_link_health(self.session, self.bdf, bridge_bdfs=self.bridge_bdfs)

    def read_telemetry(
        self, *, usb_device: "UsbDeviceInfo | None" = None
    ) -> "ChestnutDockTelemetry":
        from chestnut_pci.telemetry import (  # noqa: PLC0415 - telemetry imports this module
            read_chestnut_dock_telemetry,
        )

        return read_chestnut_dock_telemetry(self.session, endpoint=self, usb_device=usb_device)

    def clear_aer_errors(self) -> "ChestnutDockTelemetry":
        """Acknowledge the path's link-error flags and return the reading that was cleared."""
        from chestnut_pci.telemetry import (  # noqa: PLC0415 - telemetry imports this module
            clear_pci_aer_errors,
        )

        reported = self.read_telemetry()
        clear_pci_aer_errors(self.session, reported.fabric)
        return reported

    def close(self) -> None:
        self.session.close()


@dataclass(frozen=True, slots=True)
class _ConfigSnapshot:
    bus: int
    device: int
    function: int
    offset: int
    value: int
    size: int


@dataclass(frozen=True, slots=True)
class _RebarSnapshot:
    control: _ConfigSnapshot
    resized_control: int


@dataclass(frozen=True, slots=True)
class _PciSnapshot:
    bridges: tuple[_ConfigSnapshot, ...] = ()
    bridge_aspms: tuple[_ConfigSnapshot, ...] = ()
    endpoint_command: _ConfigSnapshot | None = None
    bars: tuple[_ConfigSnapshot, ...] = ()
    rebar_entries: tuple[_RebarSnapshot, ...] = ()
    endpoint_aspm: _ConfigSnapshot | None = None


@dataclass(frozen=True, slots=True)
class _EndpointFilter:
    base_class: int | None
    vendor_id: int | None
    device_id: int | None

    def matches(self, identity: PciIdentity) -> bool:
        return (
            (self.base_class is None or identity.base_class == self.base_class)
            and (self.vendor_id is None or identity.vendor_id == self.vendor_id)
            and (self.device_id is None or identity.device_id == self.device_id)
        )


def _bdf_read(session: "PciTransport", bdf: PciBdf, offset: int, size: int = 4) -> int:
    return session.pci_config_read(bdf.bus, bdf.device, bdf.function, offset, size)


def _bdf_write(
    session: "PciTransport",
    bdf: PciBdf,
    offset: int,
    value: int,
    size: int = 4,
) -> None:
    session.pci_config_write(bdf.bus, bdf.device, bdf.function, offset, value, size)


def read_pci_identity(session: "PciTransport", bdf: PciBdf) -> PciIdentity:
    id_reg = _bdf_read(session, bdf, 0x00, 4)
    vendor_id = id_reg & 0xFFFF
    device_id = (id_reg >> 16) & 0xFFFF
    if vendor_id in (0x0000, 0xFFFF):
        msg = f"No PCI function present at {bdf} (vendor_id=0x{vendor_id:04X})"
        raise PciTopologyError(msg)
    class_reg = _bdf_read(session, bdf, _PCI_CLASS_REVISION, 4)
    return PciIdentity(
        vendor_id=vendor_id,
        device_id=device_id,
        revision_id=class_reg & 0xFF,
        class_code=(class_reg >> 8) & 0xFFFFFF,
    )


def _locate_pcie_capability(session: "PciTransport", bdf: PciBdf) -> int:
    raw_pointer = _bdf_read(session, bdf, _PCI_CAPABILITY_POINTER, size=1)
    if raw_pointer == _PCI_UNIMPLEMENTED_BYTE:
        msg = f"Unreadable PCI capability pointer (0xFF) at {bdf}"
        raise PciCapabilityError(msg)
    pointer = raw_pointer & _PCI_STD_CAP_MAX
    visited: set[int] = set()
    while pointer != 0:
        if not _PCI_STD_CAP_MIN <= pointer <= _PCI_STD_CAP_MAX:
            msg = f"Invalid standard PCI capability pointer 0x{pointer:02X} at {bdf}"
            raise PciCapabilityError(msg)
        if pointer in visited:
            msg = f"Standard PCI capability loop at 0x{pointer:02X} on {bdf}"
            raise PciCapabilityError(msg)
        visited.add(pointer)

        cap_id = _bdf_read(session, bdf, pointer, size=1)
        if cap_id == _PCI_UNIMPLEMENTED_BYTE:
            msg = f"Unreadable PCI capability header (0xFF) at 0x{pointer:02X} on {bdf}"
            raise PciCapabilityError(msg)
        if cap_id == _PCI_CAPABILITY_ID_PCIE:
            if (
                pointer + _PCI_PCIE_LINK_STATUS_OFFSET + _PCI_PCIE_LINK_STATUS_SIZE
                > _PCI_EXTENDED_CAPABILITY_START
            ):
                msg = f"Truncated PCI Express capability at 0x{pointer:02X} on {bdf}"
                raise PciCapabilityError(msg)
            return pointer

        raw_pointer = _bdf_read(session, bdf, pointer + 1, size=1)
        if raw_pointer == _PCI_UNIMPLEMENTED_BYTE:
            msg = f"Unreadable next PCI capability pointer (0xFF) at 0x{pointer + 1:02X} on {bdf}"
            raise PciCapabilityError(msg)
        pointer = raw_pointer & _PCI_STD_CAP_MAX

    msg = f"PCI Express capability (0x10) not found on {bdf}"
    raise PciCapabilityError(msg)


def _decode_pcie_speed(raw: int) -> int:
    known = PcieLinkSpeed.from_pcie(raw)
    return known if known is not PcieLinkSpeed.UNKNOWN or raw == 0 else raw


def _decode_link_health(lnkcap: int, lnksta: int) -> PciLinkHealth:
    return PciLinkHealth(
        current_speed=_decode_pcie_speed(lnksta & _PCIE_LINK_SPEED_MASK),
        max_speed=_decode_pcie_speed(lnkcap & _PCIE_LINK_SPEED_MASK),
        current_width=(lnksta >> _PCIE_LINK_WIDTH_SHIFT) & _PCIE_LINK_WIDTH_MASK,
        max_width=(lnkcap >> _PCIE_LINK_WIDTH_SHIFT) & _PCIE_LINK_WIDTH_MASK,
    )


def read_pci_link_health(session: "PciTransport", bdf: PciBdf) -> PciLinkHealth:
    pointer = _locate_pcie_capability(session, bdf)
    lnkcap = _bdf_read(
        session,
        bdf,
        pointer + _PCI_PCIE_LINK_CAPABILITIES_OFFSET,
        size=4,
    )
    lnksta = _bdf_read(
        session,
        bdf,
        pointer + _PCI_PCIE_LINK_STATUS_OFFSET,
        size=_PCI_PCIE_LINK_STATUS_SIZE,
    )
    return _decode_link_health(lnkcap, lnksta)


def _probe_function_header(
    session: "PciTransport",
    bdf: PciBdf,
) -> tuple[PciIdentity, int] | None:
    try:
        id_reg = _bdf_read(session, bdf, 0x00, 4)
    except PcieCompletionError as error:
        if error.completion_status == _PCI_UNSUPPORTED_REQUEST:
            return None
        raise
    vendor_id = id_reg & 0xFFFF
    if vendor_id in (0x0000, 0xFFFF):
        return None
    device_id = (id_reg >> 16) & 0xFFFF
    class_reg = _bdf_read(session, bdf, _PCI_CLASS_REVISION, 4)
    header_dword = _bdf_read(session, bdf, _PCI_HEADER_DWORD, 4)
    header_type = (header_dword >> 16) & 0xFF
    identity = PciIdentity(
        vendor_id=vendor_id,
        device_id=device_id,
        revision_id=class_reg & 0xFF,
        class_code=(class_reg >> 8) & 0xFFFFFF,
    )
    return identity, header_type


def _program_bridge(
    session: "PciTransport",
    bdf: PciBdf,
    *,
    primary_bus: int,
    secondary_bus: int,
    subordinate_bus: int,
) -> None:
    buses = (primary_bus & 0xFF) | ((secondary_bus & 0xFF) << 8) | ((subordinate_bus & 0xFF) << 16)
    _bdf_write(session, bdf, _PCI_PRIMARY_BUS, buses)
    _bdf_write(
        session,
        bdf,
        _PCI_MEMORY_WINDOW_BASE,
        (PCI_MEMORY_BASE >> 16) & 0xFFFF,
        size=2,
    )
    _bdf_write(session, bdf, _PCI_MEMORY_WINDOW_LIMIT, 0xFFFF, size=2)
    _bdf_write(
        session,
        bdf,
        _PCI_PREFETCH_WINDOW_BASE,
        (PCI_PREFETCH_MEMORY_BASE >> 16) & 0xFFFF,
        size=2,
    )
    _bdf_write(session, bdf, _PCI_PREFETCH_WINDOW_LIMIT, 0xFFFF, size=2)
    _bdf_write(
        session,
        bdf,
        _PCI_PREFETCH_BASE_UPPER32,
        PCI_PREFETCH_MEMORY_BASE >> 32,
    )
    _bdf_write(session, bdf, _PCI_PREFETCH_LIMIT_UPPER32, 0xFFFFFFFF)
    _bdf_write(session, bdf, _PCI_COMMAND, _PCI_COMMAND_EXPECTED, size=1)


def _snapshot_aspm_control(session: "PciTransport", bdf: PciBdf) -> _ConfigSnapshot | None:
    # L1 ASPM across retimers makes MMIO reads oscillate to 0xFFFFFFFF after power-on;
    # clearing Link Control ASPM bits [1:0] on path bridges and the endpoint disables L1/L0s.
    pointer = _bdf_read(session, bdf, _PCI_CAPABILITY_POINTER, size=1) & _PCI_STD_CAP_MAX
    visited: set[int] = set()
    while _PCI_STD_CAP_MIN <= pointer <= _PCI_STD_CAP_MAX and pointer not in visited:
        visited.add(pointer)
        cap_id = _bdf_read(session, bdf, pointer, size=1)
        if cap_id == _PCI_UNIMPLEMENTED_BYTE:
            return None
        if cap_id == _PCI_CAPABILITY_ID_PCIE:
            link_control_offset = pointer + _PCI_PCIE_LINK_CONTROL_OFFSET
            if link_control_offset + 2 > _PCI_EXTENDED_CAPABILITY_START:
                return None
            link_control = _bdf_read(session, bdf, link_control_offset, size=2)
            if link_control & _PCI_ASPM_CONTROL_MASK:
                return _ConfigSnapshot(
                    bdf.bus,
                    bdf.device,
                    bdf.function,
                    link_control_offset,
                    link_control,
                    2,
                )
            return None
        pointer = _bdf_read(session, bdf, pointer + 1, size=1) & _PCI_STD_CAP_MAX
    return None


def _disable_aspm(session: "PciTransport", aspm_control: _ConfigSnapshot | None) -> None:
    if aspm_control is None:
        return
    bdf = PciBdf(aspm_control.bus, aspm_control.device, aspm_control.function)
    _bdf_write(
        session,
        bdf,
        aspm_control.offset,
        aspm_control.value & ~_PCI_ASPM_CONTROL_MASK,
        size=aspm_control.size,
    )
    # Read back to flush the config write before any downstream MMIO access.
    _bdf_read(session, bdf, aspm_control.offset, size=aspm_control.size)


def _validate_capability_pointer(pointer: int) -> None:
    if (
        pointer < _PCI_EXTENDED_CAPABILITY_START
        or pointer > _PCI_EXTENDED_CAPABILITY_END
        or pointer & 0x3
    ):
        msg = f"Invalid extended capability pointer 0x{pointer:03X}"
        raise PciCapabilityError(msg)


def _primary_bar_headers(session: "PciTransport", bdf: PciBdf) -> dict[int, int]:
    headers: dict[int, int] = {}
    index = 0
    while index < _PCI_BAR_COUNT:
        cfg = _bdf_read(session, bdf, _PCI_BAR0 + 4 * index)
        headers[index] = cfg
        is_mem_64 = (cfg & 0x1) == 0 and ((cfg >> 1) & 0x3) == _PCI_MEM_TYPE_64BIT
        if is_mem_64 and index < _PCI_BAR_COUNT - 1:
            index += 2
        else:
            index += 1
    return headers


def _parse_rebar_entry(  # noqa: PLR0913
    session: "PciTransport",
    bdf: PciBdf,
    *,
    pointer: int,
    entry_idx: int,
    ctrl0: int,
    bar_headers: dict[int, int],
    seen_bars: set[int],
) -> _RebarSnapshot:
    cap_offset = pointer + _PCI_REBAR_CAP_OFFSET + _PCI_REBAR_ENTRY_STRIDE * entry_idx
    ctrl_offset = pointer + _PCI_REBAR_CTRL_OFFSET + _PCI_REBAR_ENTRY_STRIDE * entry_idx
    supported_sizes = (_bdf_read(session, bdf, cap_offset) >> 4) & 0x0FFF_FFFF
    if supported_sizes == 0:
        msg = f"Resizable-BAR capability at 0x{pointer:03X} entry {entry_idx} has no sizes"
        raise PciCapabilityError(msg)

    control = ctrl0 if entry_idx == 0 else _bdf_read(session, bdf, ctrl_offset)
    bar_index = control & 0x7
    if bar_index >= _PCI_BAR_COUNT:
        msg = (
            f"Resizable-BAR capability at 0x{pointer:03X} entry {entry_idx} "
            f"has out-of-range BAR index {bar_index}"
        )
        raise PciCapabilityError(msg)
    if bar_index in seen_bars:
        msg = f"Duplicate resizable-BAR entry targeting BAR{bar_index}"
        raise PciCapabilityError(msg)
    seen_bars.add(bar_index)

    bar_cfg = bar_headers.get(bar_index)
    if bar_cfg is None:
        msg = (
            f"Resizable-BAR entry targets BAR{bar_index}, which is the upper "
            "dword of a 64-bit BAR rather than a primary BAR"
        )
        raise PciCapabilityError(msg)
    if bar_cfg & 0x1:
        msg = f"Resizable-BAR entry targets I/O BAR{bar_index}; expected memory BAR"
        raise PciCapabilityError(msg)

    is_64bit = ((bar_cfg >> 1) & 0x3) == _PCI_MEM_TYPE_64BIT
    prefetch = bool(bar_cfg & 0x8)
    usable_mask = (
        _PCI_REBAR_USABLE_64BIT_PREFETCH_MASK
        if (is_64bit and prefetch)
        else _PCI_REBAR_USABLE_32BIT_MASK
    )
    usable_sizes = supported_sizes & usable_mask
    if usable_sizes == 0:
        msg = (
            f"Resizable-BAR capability at 0x{pointer:03X} entry {entry_idx} "
            f"has no usable sizes for BAR{bar_index}"
        )
        raise PciCapabilityError(msg)

    max_size_index = usable_sizes.bit_length() - 1
    new_control = (control & ~_PCI_REBAR_CTRL_SIZE_MASK) | (max_size_index << 8)
    return _RebarSnapshot(
        _ConfigSnapshot(bdf.bus, bdf.device, bdf.function, ctrl_offset, control, 4),
        new_control,
    )


def _parse_rebar_capability(
    session: "PciTransport",
    bdf: PciBdf,
    pointer: int,
    bar_headers: dict[int, int],
    seen_bars: set[int],
) -> list[_RebarSnapshot]:
    if pointer + _PCI_REBAR_CTRL_OFFSET > _PCI_EXTENDED_CAPABILITY_END:
        msg = f"Truncated resizable-BAR capability at 0x{pointer:03X}"
        raise PciCapabilityError(msg)
    ctrl0 = _bdf_read(session, bdf, pointer + _PCI_REBAR_CTRL_OFFSET)
    num_bars = (ctrl0 >> 5) & 0x7
    if not 1 <= num_bars <= _PCI_BAR_COUNT:
        msg = (
            f"Resizable-BAR capability at 0x{pointer:03X} reported invalid "
            f"num_bars={num_bars} (expected 1..6)"
        )
        raise PciCapabilityError(msg)
    last_ctrl = pointer + _PCI_REBAR_CTRL_OFFSET + _PCI_REBAR_ENTRY_STRIDE * (num_bars - 1)
    if last_ctrl > _PCI_EXTENDED_CAPABILITY_END:
        msg = f"Truncated resizable-BAR table at 0x{pointer:03X} for num_bars={num_bars}"
        raise PciCapabilityError(msg)

    return [
        _parse_rebar_entry(
            session,
            bdf,
            pointer=pointer,
            entry_idx=entry_idx,
            ctrl0=ctrl0,
            bar_headers=bar_headers,
            seen_bars=seen_bars,
        )
        for entry_idx in range(num_bars)
    ]


def _snapshot_rebar_controls(
    session: "PciTransport",
    bdf: PciBdf,
) -> tuple[_RebarSnapshot, ...]:
    bar_headers = _primary_bar_headers(session, bdf)
    pointer = _PCI_EXTENDED_CAPABILITY_START
    visited: set[int] = set()
    seen_bars: set[int] = set()
    controls: list[_RebarSnapshot] = []
    while pointer:
        _validate_capability_pointer(pointer)
        if pointer in visited:
            msg = f"Extended capability loop at 0x{pointer:03X}"
            raise PciCapabilityError(msg)
        visited.add(pointer)

        header = _bdf_read(session, bdf, pointer)
        if header & 0xFFFF == _PCI_REBAR_CAPABILITY_ID:
            controls.extend(_parse_rebar_capability(session, bdf, pointer, bar_headers, seen_bars))

        pointer = (header >> 20) & 0xFFF
    return tuple(controls)


def _apply_rebar_controls(
    session: "PciTransport",
    controls: tuple[_RebarSnapshot, ...],
) -> None:
    for rebar in controls:
        ctrl = rebar.control
        session.pci_config_write(
            ctrl.bus,
            ctrl.device,
            ctrl.function,
            ctrl.offset,
            rebar.resized_control,
            ctrl.size,
        )


def _read_bar_size(
    session: "PciTransport",
    bdf: PciBdf,
    index: int,
    *,
    is_64bit: bool,
    allow_unimplemented: bool = False,
) -> int:
    offset = _PCI_BAR0 + 4 * index
    _bdf_write(session, bdf, offset, 0xFFFFFFFF)
    low_mask = _bdf_read(session, bdf, offset) & 0xFFFFFFF0
    high_mask = 0
    if is_64bit:
        _bdf_write(session, bdf, offset + 4, 0xFFFFFFFF)
        high_mask = _bdf_read(session, bdf, offset + 4)

    if allow_unimplemented and low_mask == 0 and high_mask == 0:
        return 0

    width_mask = 0xFFFFFFFFFFFFFFFF if is_64bit else 0xFFFFFFFF
    size = (~((high_mask << 32) | low_mask) + 1) & width_mask
    minimum_bar_size = 0x10
    if size < minimum_bar_size or size & (size - 1):
        msg = f"BAR{index} returned invalid size mask 0x{size:X}"
        raise PciBarError(msg)
    return size


def _assign_bar_addresses(
    session: "PciTransport",
    bdf: PciBdf,
) -> tuple[PciBarInfo, ...]:
    last_bar_index = _PCI_BAR_COUNT - 1
    next_addresses = [PCI_MEMORY_BASE, PCI_PREFETCH_MEMORY_BASE]
    bars: list[PciBarInfo] = []
    index = 0
    while index < _PCI_BAR_COUNT:
        offset = _PCI_BAR0 + 4 * index
        config = _bdf_read(session, bdf, offset)
        if config & 0x1:
            index += 1
            continue

        memory_type = (config >> 1) & 0x3
        if memory_type not in (0, _PCI_MEM_TYPE_64BIT):
            msg = f"BAR{index} has unsupported memory type 0b{memory_type:02b}"
            raise PciBarError(msg)
        is_64bit = memory_type == _PCI_MEM_TYPE_64BIT
        if is_64bit and index == last_bar_index:
            msg = "BAR5 cannot be a 64-bit BAR without an upper register"
            raise PciBarError(msg)
        prefetch = bool(config & 0x8)
        size = _read_bar_size(
            session,
            bdf,
            index,
            is_64bit=is_64bit,
            allow_unimplemented=(config == 0),
        )
        if size == 0:
            index += 1
            continue
        address_kind = int(prefetch)
        alignment = max(size, _PCI_BAR_ALIGNMENT)
        base = (next_addresses[address_kind] + alignment - 1) & -alignment
        address_limit = 1 << (64 if is_64bit else 32)
        if base + size > address_limit:
            width = 64 if is_64bit else 32
            msg = f"BAR{index} does not fit in its {width}-bit window"
            raise PciBarError(msg)
        if not prefetch and base + size > (1 << 32):
            msg = f"BAR{index} does not fit in the 32-bit non-prefetchable bridge window"
            raise PciBarError(msg)

        _bdf_write(session, bdf, offset, base & 0xFFFFFFFF)
        if is_64bit:
            _bdf_write(session, bdf, offset + 4, base >> 32)
        bars.append(PciBarInfo(index, base, size, prefetch, is_64bit))
        next_addresses[address_kind] = base + (
            (size + _PCI_BAR_ALIGNMENT - 1) & -_PCI_BAR_ALIGNMENT
        )
        index += 2 if is_64bit else 1

    _bdf_write(session, bdf, _PCI_COMMAND, _PCI_COMMAND_EXPECTED, size=1)
    return tuple(bars)


def _snapshot_register(
    session: "PciTransport",
    bdf: PciBdf,
    offset: int,
    size: int,
) -> _ConfigSnapshot:
    return _ConfigSnapshot(
        bdf.bus,
        bdf.device,
        bdf.function,
        offset,
        _bdf_read(session, bdf, offset, size),
        size,
    )


def _snapshot_bridge(session: "PciTransport", bdf: PciBdf) -> tuple[_ConfigSnapshot, ...]:
    return tuple(
        _snapshot_register(session, bdf, offset, size) for offset, size in _BRIDGE_REGISTERS
    )


def _snapshot_endpoint(
    session: "PciTransport",
    bdf: PciBdf,
) -> tuple[
    _ConfigSnapshot,
    tuple[_ConfigSnapshot, ...],
    tuple[_RebarSnapshot, ...],
    _ConfigSnapshot | None,
]:
    endpoint_command = _snapshot_register(session, bdf, _PCI_COMMAND, 1)
    bars = tuple(
        _snapshot_register(session, bdf, _PCI_BAR0 + 4 * index, 4)
        for index in range(_PCI_BAR_COUNT)
    )
    rebar_entries = _snapshot_rebar_controls(session, bdf)
    endpoint_aspm = _snapshot_aspm_control(session, bdf)
    return endpoint_command, bars, rebar_entries, endpoint_aspm


def _restore_register(
    session: "PciTransport",
    snapshot: _ConfigSnapshot,
    rollback_errors: list[Exception],
) -> None:
    try:
        session.pci_config_write(
            snapshot.bus,
            snapshot.device,
            snapshot.function,
            snapshot.offset,
            snapshot.value,
            snapshot.size,
        )
    except Exception as error:  # noqa: BLE001
        rollback_errors.append(error)


def _rollback(session: "PciTransport", snapshot: _PciSnapshot) -> tuple[Exception, ...]:
    rollback_errors: list[Exception] = []
    command = snapshot.endpoint_command
    if command is not None:
        disabled_command = _ConfigSnapshot(
            command.bus,
            command.device,
            command.function,
            command.offset,
            command.value & ~_PCI_DECODE_COMMAND_MASK,
            command.size,
        )
        _restore_register(session, disabled_command, rollback_errors)
    for rebar in reversed(snapshot.rebar_entries):
        _restore_register(session, rebar.control, rollback_errors)
    for bar in reversed(snapshot.bars):
        _restore_register(session, bar, rollback_errors)
    if snapshot.endpoint_aspm is not None:
        _restore_register(session, snapshot.endpoint_aspm, rollback_errors)
    if command is not None:
        _restore_register(session, command, rollback_errors)
    for bridge_aspm in reversed(snapshot.bridge_aspms):
        _restore_register(session, bridge_aspm, rollback_errors)
    for bridge in reversed(snapshot.bridges):
        _restore_register(session, bridge, rollback_errors)
    return tuple(rollback_errors)


def _allocate_bus_number(used_buses: set[int], *, min_bus: int = 1) -> int:
    for candidate in range(max(1, min_bus), _PCI_MAX_BUS + 1):
        if candidate not in used_buses:
            return candidate
    msg = "Exhausted available PCI bus numbers during bridge enumeration"
    raise PciTopologyError(msg)


def _validate_endpoint_filter(
    base_class: int | None,
    vendor_id: int | None,
    device_id: int | None,
) -> _EndpointFilter:
    if base_class is not None and not 0 <= base_class <= _PCI_MAX_BUS:
        msg = f"PCI base_class must be in 0..255, got {base_class}"
        raise PciConfigError(msg)
    if vendor_id is not None and not 0 <= vendor_id <= _PCI_MAX_U16:
        msg = f"PCI vendor_id must be in 0..0xFFFF, got {vendor_id}"
        raise PciConfigError(msg)
    if device_id is not None and not 0 <= device_id <= _PCI_MAX_U16:
        msg = f"PCI device_id must be in 0..0xFFFF, got {device_id}"
        raise PciConfigError(msg)
    return _EndpointFilter(base_class=base_class, vendor_id=vendor_id, device_id=device_id)


@dataclass(slots=True)
class _PciTopologyWalker:
    session: "PciTransport"
    target: _EndpointFilter
    path_bridge_bdfs: list[PciBdf] = field(default_factory=list)
    bridge_frames: list[tuple[_ConfigSnapshot, ...]] = field(default_factory=list)
    bridge_aspms: list[_ConfigSnapshot] = field(default_factory=list)
    visited_buses: set[int] = field(default_factory=lambda: {0})
    reserved_sibling_buses: set[int] = field(default_factory=set)
    snapshot: _PciSnapshot = field(default_factory=_PciSnapshot)

    def sync_bridge_snapshot(self) -> None:
        flat_bridges = tuple(entry for frame in self.bridge_frames for entry in frame)
        self.snapshot = _PciSnapshot(
            bridges=flat_bridges,
            bridge_aspms=tuple(self.bridge_aspms),
        )

    def _scan_bus_functions(
        self,
        bus: int,
    ) -> tuple[tuple[PciBdf, PciIdentity] | None, list[PciBdf]]:
        child_bridges: list[PciBdf] = []
        for device in range(_PCI_MAX_DEVICE + 1):
            fn0_bdf = PciBdf(bus, device, 0)
            probed0 = _probe_function_header(self.session, fn0_bdf)
            if probed0 is None:
                continue
            fn0_identity, fn0_header = probed0
            functions = (
                range(_PCI_MAX_FUNCTION + 1)
                if (fn0_header & _PCI_HEADER_MULTIFUNCTION_BIT)
                else (0,)
            )
            for fn in functions:
                if fn == 0:
                    cur_bdf, cur_identity, cur_header = fn0_bdf, fn0_identity, fn0_header
                else:
                    cur_bdf = PciBdf(bus, device, fn)
                    probed = _probe_function_header(self.session, cur_bdf)
                    if probed is None:
                        continue
                    cur_identity, cur_header = probed

                layout = cur_header & _PCI_HEADER_LAYOUT_MASK
                if layout == _PCI_HEADER_TYPE_ENDPOINT and self.target.matches(cur_identity):
                    return (cur_bdf, cur_identity), child_bridges
                if layout == _PCI_HEADER_TYPE_BRIDGE:
                    child_bridges.append(cur_bdf)
        return None, child_bridges

    def _inspect_warm_siblings(
        self,
        parent_bus: int,
        child_bridges: list[PciBdf],
    ) -> dict[PciBdf, tuple[int, int] | None]:
        warm_ranges: dict[PciBdf, tuple[int, int] | None] = {}
        unavailable = self.visited_buses | self.reserved_sibling_buses
        claimed_by_siblings: set[int] = set()
        for bridge_bdf in child_bridges:
            bus_nums = _bdf_read(self.session, bridge_bdf, _PCI_PRIMARY_BUS)
            orig_sec = (bus_nums >> 8) & 0xFF
            orig_sub = (bus_nums >> 16) & 0xFF
            if parent_bus < orig_sec <= orig_sub <= _PCI_MAX_BUS and all(
                b not in unavailable and b not in claimed_by_siblings
                for b in range(orig_sec, orig_sub + 1)
            ):
                warm_ranges[bridge_bdf] = (orig_sec, orig_sub)
                claimed_by_siblings.update(range(orig_sec, orig_sub + 1))
            else:
                warm_ranges[bridge_bdf] = None
        return warm_ranges

    def _pop_and_restore_dead_bridge(self) -> None:
        popped = self.bridge_frames.pop()
        self.path_bridge_bdfs.pop()
        self.sync_bridge_snapshot()
        for reg in reversed(popped):
            self.session.pci_config_write(
                reg.bus,
                reg.device,
                reg.function,
                reg.offset,
                reg.value,
                reg.size,
            )

    @staticmethod
    def _later_sibling_buses(
        later_bridges: list[PciBdf],
        warm_ranges: dict[PciBdf, tuple[int, int] | None],
    ) -> set[int]:
        buses: set[int] = set()
        for later_bdf in later_bridges:
            later_range = warm_ranges[later_bdf]
            if later_range is not None:
                buses.update(range(later_range[0], later_range[1] + 1))
        return buses

    def walk_bus(self, bus: int, depth: int) -> tuple[PciBdf, PciIdentity, int] | None:
        direct_match, child_bridges = self._scan_bus_functions(bus)
        if direct_match is not None:
            return direct_match[0], direct_match[1], bus
        if not child_bridges:
            return None
        if depth >= MAX_PCI_BRIDGE_DEPTH:
            msg = (
                f"PCI bridge hierarchy exceeded maximum depth of {MAX_PCI_BRIDGE_DEPTH} hops "
                f"at bus 0x{bus:02X}"
            )
            raise PciTopologyError(msg)

        warm_ranges = self._inspect_warm_siblings(bus, child_bridges)
        for idx, bridge_bdf in enumerate(child_bridges):
            other_sibling_buses = self._later_sibling_buses(
                child_bridges[idx + 1 :],
                warm_ranges,
            )
            warm_range = warm_ranges[bridge_bdf]
            if warm_range is not None:
                sec_bus = warm_range[0]
            else:
                blocked = self.visited_buses | self.reserved_sibling_buses | other_sibling_buses
                sec_bus = _allocate_bus_number(blocked, min_bus=bus + 1)
            self.visited_buses.add(sec_bus)

            self.bridge_frames.append(_snapshot_bridge(self.session, bridge_bdf))
            self.path_bridge_bdfs.append(bridge_bdf)
            self.sync_bridge_snapshot()

            _program_bridge(
                self.session,
                bridge_bdf,
                primary_bus=bus,
                secondary_bus=sec_bus,
                subordinate_bus=_PCI_MAX_BUS,
            )
            prev_reserved = set(self.reserved_sibling_buses)
            self.reserved_sibling_buses.update(other_sibling_buses)
            try:
                found = self.walk_bus(sec_bus, depth + 1)
            finally:
                self.reserved_sibling_buses = prev_reserved
            if found is not None:
                ep_bdf, ep_id, subtree_max = found
                tight_sub = max(sec_bus, subtree_max)
                if tight_sub != _PCI_MAX_BUS:
                    tight_buses = (
                        (bus & 0xFF) | ((sec_bus & 0xFF) << 8) | ((tight_sub & 0xFF) << 16)
                    )
                    _bdf_write(self.session, bridge_bdf, _PCI_PRIMARY_BUS, tight_buses)
                bus_max = max(
                    [
                        tight_sub,
                        *(
                            rng[1]
                            for bdf, rng in warm_ranges.items()
                            if bdf != bridge_bdf and rng is not None
                        ),
                    ]
                )
                return ep_bdf, ep_id, bus_max

            self._pop_and_restore_dead_bridge()
            if warm_range is not None:
                self.visited_buses.update(range(warm_range[0], warm_range[1] + 1))
        return None

    def locate_required_endpoint(self) -> tuple[PciBdf, PciIdentity]:
        located = self.walk_bus(0, 0)
        if located is None:
            msg = (
                "No matching PCI endpoint discovered "
                f"(base_class={self.target.base_class}, vendor_id={self.target.vendor_id}, "
                f"device_id={self.target.device_id})"
            )
            raise PciTopologyError(msg)
        return located[0], located[1]

    def configure_endpoint(
        self,
        endpoint_bdf: PciBdf,
        endpoint_identity: PciIdentity,
    ) -> PciEndpoint:
        for bridge_bdf in self.path_bridge_bdfs:
            bridge_aspm = _snapshot_aspm_control(self.session, bridge_bdf)
            if bridge_aspm is not None:
                self.bridge_aspms.append(bridge_aspm)
                self.sync_bridge_snapshot()
                _disable_aspm(self.session, bridge_aspm)

        endpoint_command, bars_snap, rebar_entries, endpoint_aspm = _snapshot_endpoint(
            self.session,
            endpoint_bdf,
        )
        flat_bridges = tuple(entry for frame in self.bridge_frames for entry in frame)
        self.snapshot = _PciSnapshot(
            bridges=flat_bridges,
            bridge_aspms=tuple(self.bridge_aspms),
            endpoint_command=endpoint_command,
            bars=bars_snap,
            rebar_entries=rebar_entries,
            endpoint_aspm=endpoint_aspm,
        )

        _bdf_write(
            self.session,
            endpoint_bdf,
            _PCI_COMMAND,
            endpoint_command.value & ~_PCI_DECODE_COMMAND_MASK,
            size=1,
        )
        _disable_aspm(self.session, endpoint_aspm)
        _apply_rebar_controls(self.session, rebar_entries)
        assigned_bars = _assign_bar_addresses(self.session, endpoint_bdf)
        return PciEndpoint(
            session=self.session,
            bdf=endpoint_bdf,
            identity=endpoint_identity,
            bars=assigned_bars,
            bridge_bdfs=tuple(self.path_bridge_bdfs),
        )


def open_pci_endpoint(
    session: "PciTransport",
    *,
    base_class: int | None = PCI_DISPLAY_BASE_CLASS,
    vendor_id: int | None = None,
    device_id: int | None = None,
    check_endpoint: "Callable[[PciBdf, PciIdentity], None] | None" = None,
) -> PciEndpoint:
    """Route the bridges to the first matching endpoint, then configure it and its BARs.

    ``check_endpoint`` is called with the located endpoint's address and identity after the
    bridges are routed to it and before anything is written to it or its path's link
    settings. Whatever it raises is raised after the bridges are put back as they were
    found, so a caller can refuse a card without changing it.
    """
    target = _validate_endpoint_filter(base_class, vendor_id, device_id)
    session.verify_link()
    walker = _PciTopologyWalker(session=session, target=target)
    try:
        endpoint_bdf, endpoint_identity = walker.locate_required_endpoint()
        if check_endpoint is not None:
            check_endpoint(endpoint_bdf, endpoint_identity)
        return walker.configure_endpoint(endpoint_bdf, endpoint_identity)
    except Exception as setup_error:
        rollback_errors = _rollback(session, walker.snapshot)
        if rollback_errors:
            raise PciRollbackError(setup_error, rollback_errors) from setup_error
        raise


def _setup_legacy_bridge(session: "PciTransport", bus: int, gpu_bus: int) -> None:
    _program_bridge(
        session,
        PciBdf(bus, 0, 0),
        primary_bus=0,
        secondary_bus=bus + 1,
        subordinate_bus=gpu_bus,
    )


def _snapshot_legacy_configuration(session: "PciTransport", gpu_bus: int) -> _PciSnapshot:
    bridges = tuple(
        entry for bus in range(gpu_bus) for entry in _snapshot_bridge(session, PciBdf(bus, 0, 0))
    )
    gpu_bdf = PciBdf(gpu_bus, 0, 0)
    endpoint_command, bars, rebar_entries, endpoint_aspm = _snapshot_endpoint(session, gpu_bdf)
    return _PciSnapshot(
        bridges=bridges,
        bridge_aspms=(),
        endpoint_command=endpoint_command,
        bars=bars,
        rebar_entries=rebar_entries,
        endpoint_aspm=endpoint_aspm,
    )


def _setup_pci_bars_cold(session: "PciTransport", gpu_bus: int) -> tuple[PciBarInfo, ...]:
    # Program unrouted upstream bridges progressively from bus 0 so downstream buses respond.
    bridge_snapshots: list[_ConfigSnapshot] = []
    snapshot = _PciSnapshot()
    gpu_bdf = PciBdf(gpu_bus, 0, 0)
    try:
        for bus in range(gpu_bus):
            bridge_snapshots.extend(_snapshot_bridge(session, PciBdf(bus, 0, 0)))
            snapshot = _PciSnapshot(bridges=tuple(bridge_snapshots))
            _setup_legacy_bridge(session, bus, gpu_bus)
        endpoint_command, bars, rebar_entries, endpoint_aspm = _snapshot_endpoint(session, gpu_bdf)
        snapshot = _PciSnapshot(
            bridges=tuple(bridge_snapshots),
            bridge_aspms=(),
            endpoint_command=endpoint_command,
            bars=bars,
            rebar_entries=rebar_entries,
            endpoint_aspm=endpoint_aspm,
        )
        _bdf_write(
            session,
            gpu_bdf,
            _PCI_COMMAND,
            endpoint_command.value & ~_PCI_DECODE_COMMAND_MASK,
            size=1,
        )
        _disable_aspm(session, endpoint_aspm)
        _apply_rebar_controls(session, rebar_entries)
        return _assign_bar_addresses(session, gpu_bdf)
    except Exception as setup_error:
        rollback_errors = _rollback(session, snapshot)
        if rollback_errors:
            raise PciRollbackError(setup_error, rollback_errors) from setup_error
        raise


def setup_pci_bars(
    session: "PciTransport",
    *,
    gpu_bus: int | None = None,
) -> tuple[PciBarInfo, ...]:
    if gpu_bus is None:
        return open_pci_endpoint(session).bars
    if not 1 <= gpu_bus <= _PCI_MAX_BUS:
        msg = f"GPU bus must be in 1..255, got {gpu_bus}"
        raise PciConfigError(msg)
    session.verify_link()
    try:
        snapshot = _snapshot_legacy_configuration(session, gpu_bus)
    except PcieCompletionError as error:
        if error.completion_status != _PCI_UNSUPPORTED_REQUEST:
            raise
        return _setup_pci_bars_cold(session, gpu_bus)
    if snapshot.endpoint_command is None:
        msg = "GPU command register snapshot is missing"
        raise PciConfigError(msg)
    gpu_bdf = PciBdf(gpu_bus, 0, 0)
    try:
        _bdf_write(
            session,
            gpu_bdf,
            _PCI_COMMAND,
            snapshot.endpoint_command.value & ~_PCI_DECODE_COMMAND_MASK,
            size=1,
        )
        for bus in range(gpu_bus):
            _setup_legacy_bridge(session, bus, gpu_bus)
        _disable_aspm(session, snapshot.endpoint_aspm)
        _apply_rebar_controls(session, snapshot.rebar_entries)
        return _assign_bar_addresses(session, gpu_bdf)
    except Exception as setup_error:
        rollback_errors = _rollback(session, snapshot)
        if rollback_errors:
            raise PciRollbackError(setup_error, rollback_errors) from setup_error
        raise
