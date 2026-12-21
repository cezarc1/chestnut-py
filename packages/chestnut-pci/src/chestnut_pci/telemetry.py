from collections.abc import Mapping
from dataclasses import dataclass
from enum import KEEP, IntEnum, IntFlag, StrEnum
from typing import TYPE_CHECKING, NamedTuple, Protocol, TypeVar, runtime_checkable

from chestnut_pci.pci import (
    _PCI_EXTENDED_CAPABILITY_END,
    _PCI_EXTENDED_CAPABILITY_START,
    _PCI_HEADER_LAYOUT_MASK,
    _PCI_HEADER_TYPE_BRIDGE,
    _PCI_PCIE_LINK_CAPABILITIES_OFFSET,
    _PCI_PCIE_LINK_STATUS_OFFSET,
    _PCI_PRIMARY_BUS,
    MAX_PCI_BRIDGE_DEPTH,
    PciBdf,
    PciCapabilityError,
    PciLinkHealth,
    _bdf_read,
    _bdf_write,
    _decode_link_health,
    _locate_pcie_capability,
    _probe_function_header,
    _snapshot_rebar_controls,
)
from chestnut_pci.usb_session import (
    _LTSSM_ADDRESS,
    _LTSSM_LINK_UP,
    ASM24_FENCE_XDATA_ADDR,
    PciIdentity,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from chestnut_pci.pci import PciEndpoint
    from chestnut_pci.usb import UsbDeviceInfo
    from chestnut_pci.usb_session import PciTransport

# Bridge firmware builds whose XDATA register meanings were checked on real hardware. Each
# read also cross-checks the identity register against the bridge's own PCI IDs.
VERIFIED_ASM24_FIRMWARE_BUILDS: frozenset[str] = frozenset({"8516b768-CLEAN"})

_ASM24_IDENTITY_XDATA_ADDR = 0xB410
_ASM24_IDENTITY_SIZE = 4

_PCIE_CAPABILITIES_OFFSET = 0x02
_PCIE_CAPABILITY_VERSION_MASK = 0xF
_PCIE_PORT_TYPE_SHIFT = 4
_PCIE_PORT_TYPE_MASK = 0xF
_PCIE_SLOT_IMPLEMENTED_BIT = 1 << 8
_PCIE_LNKCAP_DLL_REPORTING_BIT = 1 << 20
_PCIE_LNKSTA_DLL_ACTIVE_BIT = 1 << 13
_PCIE_SLOT_STATUS_OFFSET = 0x1A
_PCIE_SLOT_PRESENCE_DETECT_BIT = 1 << 6
_PCIE_LINK_STATUS_2_OFFSET = 0x32
_PCIE_LNKSTA2_EQ_COMPLETE_BIT = 1 << 1
# Link Status 2 only exists from version 2 of the PCI Express capability onwards.
_PCIE_VERSION_WITH_LINK_STATUS_2 = 2

_AER_CAPABILITY_ID = 0x0001
_AER_UNCORRECTABLE_STATUS = 0x04
_AER_UNCORRECTABLE_MASK = 0x08
_AER_UNCORRECTABLE_SEVERITY = 0x0C
_AER_CORRECTABLE_STATUS = 0x10
_AER_CORRECTABLE_MASK = 0x14
_AER_HEADER_LOG = 0x1C
_AER_HEADER_LOG_WORDS = 4
_NO_HEADER_LOG = (0, 0, 0, 0)
_ABSENT_CAPABILITY_HEADERS = frozenset({0x0000_0000, 0xFFFF_FFFF})


class PciePortType(IntEnum):
    """PCI Express Capability Device/Port Type (bits 7:4 of the PCIe Capabilities register)."""

    ENDPOINT = 0x0
    LEGACY_ENDPOINT = 0x1
    ROOT_PORT = 0x4
    UPSTREAM_PORT = 0x5
    DOWNSTREAM_PORT = 0x6
    PCIE_TO_PCI_BRIDGE = 0x7
    PCI_TO_PCIE_BRIDGE = 0x8
    ROOT_COMPLEX_INTEGRATED_ENDPOINT = 0x9
    ROOT_COMPLEX_EVENT_COLLECTOR = 0xA

    @classmethod
    def from_pcie(cls, code: int) -> "PciePortType | None":
        try:
            return cls(code)
        except ValueError:
            return None


class PciAerCorrectable(IntFlag, boundary=KEEP):
    """PCI Express AER Correctable Error Status bitmask (unknown hardware bits are preserved)."""

    RECEIVER_ERROR = 1 << 0
    BAD_TLP = 1 << 6
    BAD_DLLP = 1 << 7
    REPLAY_NUMBER_ROLLOVER = 1 << 8
    REPLAY_TIMER_TIMEOUT = 1 << 12
    ADVISORY_NON_FATAL_ERROR = 1 << 13
    CORRECTED_INTERNAL_ERROR = 1 << 14
    HEADER_LOG_OVERFLOW = 1 << 15


class PciAerUncorrectable(IntFlag, boundary=KEEP):
    """PCI Express AER Uncorrectable Error Status bitmask (unknown hardware bits are preserved)."""

    DATA_LINK_PROTOCOL_ERROR = 1 << 4
    SURPRISE_DOWN = 1 << 5
    POISONED_TLP = 1 << 12
    FLOW_CONTROL_PROTOCOL_ERROR = 1 << 13
    COMPLETION_TIMEOUT = 1 << 14
    COMPLETER_ABORT = 1 << 15
    UNEXPECTED_COMPLETION = 1 << 16
    RECEIVER_OVERFLOW = 1 << 17
    MALFORMED_TLP = 1 << 18
    ECRC_ERROR = 1 << 19
    UNSUPPORTED_REQUEST = 1 << 20
    ACS_VIOLATION = 1 << 21
    UNCORRECTABLE_INTERNAL_ERROR = 1 << 22
    MC_BLOCKED_TLP = 1 << 23
    ATOMICOP_EGRESS_BLOCKED = 1 << 24
    TLP_PREFIX_BLOCKED = 1 << 25


class RebarBarSize(NamedTuple):
    """Negotiated Resizable BAR entry as ``(bar_index, size_mib)``."""

    bar_index: int
    size_mib: int


# Flag names from the PCI Express Base Specification's AER status registers, by bitmask.
_AER_CORRECTABLE_NAMES: dict[PciAerCorrectable, str] = {
    PciAerCorrectable.RECEIVER_ERROR: "Receiver Error",
    PciAerCorrectable.BAD_TLP: "Bad TLP",
    PciAerCorrectable.BAD_DLLP: "Bad DLLP",
    PciAerCorrectable.REPLAY_NUMBER_ROLLOVER: "Replay Number Rollover",
    PciAerCorrectable.REPLAY_TIMER_TIMEOUT: "Replay Timer Timeout",
    PciAerCorrectable.ADVISORY_NON_FATAL_ERROR: "Advisory Non-Fatal Error",
    PciAerCorrectable.CORRECTED_INTERNAL_ERROR: "Corrected Internal Error",
    PciAerCorrectable.HEADER_LOG_OVERFLOW: "Header Log Overflow",
}
_AER_UNCORRECTABLE_NAMES: dict[PciAerUncorrectable, str] = {
    PciAerUncorrectable.DATA_LINK_PROTOCOL_ERROR: "Data Link Protocol Error",
    PciAerUncorrectable.SURPRISE_DOWN: "Surprise Down",
    PciAerUncorrectable.POISONED_TLP: "Poisoned TLP",
    PciAerUncorrectable.FLOW_CONTROL_PROTOCOL_ERROR: "Flow Control Protocol Error",
    PciAerUncorrectable.COMPLETION_TIMEOUT: "Completion Timeout",
    PciAerUncorrectable.COMPLETER_ABORT: "Completer Abort",
    PciAerUncorrectable.UNEXPECTED_COMPLETION: "Unexpected Completion",
    PciAerUncorrectable.RECEIVER_OVERFLOW: "Receiver Overflow",
    PciAerUncorrectable.MALFORMED_TLP: "Malformed TLP",
    PciAerUncorrectable.ECRC_ERROR: "ECRC Error",
    PciAerUncorrectable.UNSUPPORTED_REQUEST: "Unsupported Request",
    PciAerUncorrectable.ACS_VIOLATION: "ACS Violation",
    PciAerUncorrectable.UNCORRECTABLE_INTERNAL_ERROR: "Uncorrectable Internal Error",
    PciAerUncorrectable.MC_BLOCKED_TLP: "MC Blocked TLP",
    PciAerUncorrectable.ATOMICOP_EGRESS_BLOCKED: "AtomicOp Egress Blocked",
    PciAerUncorrectable.TLP_PREFIX_BLOCKED: "TLP Prefix Blocked",
}
_AER_STATUS_BITS = 32

# Index of the dock's slot-facing port when no port advertises "slot implemented".
_DEFAULT_SLOT_HOP_INDEX = 1


class SlotState(StrEnum):
    """What the dock's slot holds, as far as passive config reads can tell."""

    LINK_DOWN = "link_down"
    NO_ENDPOINT = "no_endpoint"
    ENDPOINT_PRESENT = "endpoint_present"
    # Bus numbers are not programmed yet, so nothing past the dock could be looked at.
    UNKNOWN = "unknown"


@runtime_checkable
class _XdataReader(Protocol):
    def xdata_read(self, address: int, size: int) -> bytes: ...


_FlagT = TypeVar("_FlagT", bound=IntFlag)


def _flag_names(flags: _FlagT, names: Mapping[_FlagT, str]) -> tuple[str, ...]:
    flag_type = type(flags)
    return tuple(
        names.get(flag_type(1 << bit), f"bit {bit}")
        for bit in range(_AER_STATUS_BITS)
        if flags & (1 << bit)
    )


def _link_to_dict(link: PciLinkHealth | None) -> dict[str, object] | None:
    if link is None:
        return None
    return {
        "current_speed": link.current_speed,
        "max_speed": link.max_speed,
        "current_width": link.current_width,
        "max_width": link.max_width,
        "speed_degraded": link.speed_degraded,
        "width_degraded": link.width_degraded,
    }


@dataclass(frozen=True, slots=True)
class Asm24BridgeTelemetry:
    """ASM2464PD controller state, decoded only for a verified firmware build."""

    firmware_version: str
    ltssm_state: int
    link_up: bool
    bridge_vendor_id: int
    bridge_device_id: int
    dma_fence_counter: int

    def to_dict(self) -> dict[str, object]:
        return {
            "firmware_version": self.firmware_version,
            "ltssm_state": self.ltssm_state,
            "link_up": self.link_up,
            "bridge_vendor_id": self.bridge_vendor_id,
            "bridge_device_id": self.bridge_device_id,
            "dma_fence_counter": self.dma_fence_counter,
        }


@dataclass(frozen=True, slots=True)
class PciAerStatus:
    """Advanced Error Reporting flags: sticky since the last clear, not event counts."""

    cap_offset: int
    uncorrectable_raw: int
    uncorrectable_mask: int
    uncorrectable_severity: int
    correctable_raw: int
    correctable_mask: int
    # Only meaningful while an uncorrectable error is logged; zeros otherwise.
    header_log: tuple[int, int, int, int] = _NO_HEADER_LOG

    @property
    def uncorrectable_active(self) -> PciAerUncorrectable:
        return PciAerUncorrectable(self.uncorrectable_raw & ~self.uncorrectable_mask)

    @property
    def correctable_active(self) -> PciAerCorrectable:
        return PciAerCorrectable(self.correctable_raw & ~self.correctable_mask)

    @property
    def has_active_errors(self) -> bool:
        return bool(self.uncorrectable_active or self.correctable_active)

    @property
    def uncorrectable_error_names(self) -> tuple[str, ...]:
        return _flag_names(self.uncorrectable_active, _AER_UNCORRECTABLE_NAMES)

    @property
    def correctable_error_names(self) -> tuple[str, ...]:
        return _flag_names(self.correctable_active, _AER_CORRECTABLE_NAMES)

    def to_dict(self) -> dict[str, object]:
        return {
            "cap_offset": self.cap_offset,
            "uncorrectable_raw": self.uncorrectable_raw,
            "uncorrectable_mask": self.uncorrectable_mask,
            "uncorrectable_severity": self.uncorrectable_severity,
            "uncorrectable_active": int(self.uncorrectable_active),
            "uncorrectable_errors": list(self.uncorrectable_error_names),
            "correctable_raw": self.correctable_raw,
            "correctable_mask": self.correctable_mask,
            "correctable_active": int(self.correctable_active),
            "correctable_errors": list(self.correctable_error_names),
            "header_log": list(self.header_log),
            "has_active_errors": self.has_active_errors,
        }


@dataclass(frozen=True, slots=True)
class PciHopLayout:
    """Facts about one function on the path that do not change while the link stays up."""

    bdf: PciBdf
    identity: PciIdentity
    is_bridge: bool
    secondary_bus: int | None = None
    pcie_cap_offset: int | None = None
    port_type: int | None = None
    slot_implemented: bool = False
    dll_active_reporting: bool = False
    has_link_status_2: bool = False
    max_speed: int = 0
    max_width: int = 0
    aer_cap_offset: int | None = None
    aer_uncorrectable_mask: int = 0
    aer_uncorrectable_severity: int = 0
    aer_correctable_mask: int = 0


@dataclass(frozen=True, slots=True)
class PciFabricLayout:
    """Result of one capability walk; pass it back in to make repeat reads cheap."""

    hops: tuple[PciHopLayout, ...]
    rebar_sizes_mib: tuple[RebarBarSize, ...] = ()

    @property
    def endpoint_present(self) -> bool:
        return bool(self.hops) and not self.hops[-1].is_bridge


@dataclass(frozen=True, slots=True)
class PciHopTelemetry:
    bdf: PciBdf
    identity: PciIdentity
    is_bridge: bool
    # This port's own capability beside its negotiated status.
    link: PciLinkHealth | None
    eq_complete: bool | None
    # None when the port does not report data-link-layer state.
    dll_link_active: bool | None
    # None when the port has no slot.
    presence_detect: bool | None
    aer: PciAerStatus | None

    def to_dict(self) -> dict[str, object]:
        return {
            "bdf": str(self.bdf),
            "vendor_id": self.identity.vendor_id,
            "device_id": self.identity.device_id,
            "class_code": self.identity.class_code,
            "is_bridge": self.is_bridge,
            "link": _link_to_dict(self.link),
            "eq_complete": self.eq_complete,
            "dll_link_active": self.dll_link_active,
            "presence_detect": self.presence_detect,
            "aer": None if self.aer is None else self.aer.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class PciFabricTelemetry:
    hops: tuple[PciHopTelemetry, ...]
    slot_state: SlotState
    # The physical link between the dock and the card: negotiated status against the
    # weaker capability of its two ends. None while that link is down or unidentified.
    slot_link: PciLinkHealth | None
    # The addressed function's own link, which on cards with an on-die switch is internal.
    endpoint_link: PciLinkHealth | None
    rebar_sizes_mib: tuple[RebarBarSize, ...] = ()

    @property
    def has_aer_errors(self) -> bool:
        return any(hop.aer is not None and hop.aer.has_active_errors for hop in self.hops)

    def to_dict(self) -> dict[str, object]:
        return {
            "hops": [hop.to_dict() for hop in self.hops],
            "slot_state": self.slot_state.value,
            "slot_link": _link_to_dict(self.slot_link),
            "endpoint_link": _link_to_dict(self.endpoint_link),
            "rebar_sizes_mib": [list(entry) for entry in self.rebar_sizes_mib],
            "has_aer_errors": self.has_aer_errors,
        }


@dataclass(frozen=True, slots=True)
class ChestnutDockTelemetry:
    usb: "UsbDeviceInfo | None"
    bridge: Asm24BridgeTelemetry | None
    fabric: PciFabricTelemetry
    # Why ``bridge`` is None; None when the bridge snapshot is present.
    bridge_unavailable_reason: str | None = None

    def to_dict(self) -> dict[str, object]:
        usb = self.usb
        return {
            "usb": None
            if usb is None
            else {
                "vendor_id": usb.vendor_id,
                "product_id": usb.product_id,
                "product": usb.product,
                "firmware_version": usb.firmware_version,
                "serial_number": usb.serial_number,
                "location": usb.location,
                "speed": usb.usb_speed.label,
                "speed_code": int(usb.usb_speed),
                "is_superspeed": usb.usb_speed.is_superspeed,
            },
            "bridge": None if self.bridge is None else self.bridge.to_dict(),
            "bridge_unavailable_reason": self.bridge_unavailable_reason,
            "fabric": self.fabric.to_dict(),
        }


def _find_extended_capability(
    session: "PciTransport", bdf: PciBdf, capability_id: int
) -> int | None:
    pointer = _PCI_EXTENDED_CAPABILITY_START
    visited: set[int] = set()
    while pointer not in visited:
        visited.add(pointer)
        header = _bdf_read(session, bdf, pointer)
        if header in _ABSENT_CAPABILITY_HEADERS:
            return None
        if header & 0xFFFF == capability_id:
            return pointer
        pointer = (header >> 20) & 0xFFF
        if (
            pointer < _PCI_EXTENDED_CAPABILITY_START
            or pointer > _PCI_EXTENDED_CAPABILITY_END
            or pointer & 0x3
        ):
            return None
    return None


def _read_header_log(
    session: "PciTransport", bdf: PciBdf, cap_offset: int
) -> tuple[int, int, int, int]:
    words = [
        _bdf_read(session, bdf, cap_offset + _AER_HEADER_LOG + 4 * index)
        for index in range(_AER_HEADER_LOG_WORDS)
    ]
    return (words[0], words[1], words[2], words[3])


def _read_aer_flags(  # noqa: PLR0913
    session: "PciTransport",
    bdf: PciBdf,
    cap_offset: int,
    *,
    uncorrectable_mask: int,
    uncorrectable_severity: int,
    correctable_mask: int,
) -> PciAerStatus:
    uncorrectable_raw = _bdf_read(session, bdf, cap_offset + _AER_UNCORRECTABLE_STATUS)
    correctable_raw = _bdf_read(session, bdf, cap_offset + _AER_CORRECTABLE_STATUS)
    header_log = _read_header_log(session, bdf, cap_offset) if uncorrectable_raw else _NO_HEADER_LOG
    return PciAerStatus(
        cap_offset=cap_offset,
        uncorrectable_raw=uncorrectable_raw,
        uncorrectable_mask=uncorrectable_mask,
        uncorrectable_severity=uncorrectable_severity,
        correctable_raw=correctable_raw,
        correctable_mask=correctable_mask,
        header_log=header_log,
    )


def read_pci_aer_status(session: "PciTransport", bdf: PciBdf) -> PciAerStatus | None:
    """Read one function's AER flags, or None when it has no AER capability."""
    cap_offset = _find_extended_capability(session, bdf, _AER_CAPABILITY_ID)
    if cap_offset is None:
        return None
    return _read_aer_flags(
        session,
        bdf,
        cap_offset,
        uncorrectable_mask=_bdf_read(session, bdf, cap_offset + _AER_UNCORRECTABLE_MASK),
        uncorrectable_severity=_bdf_read(session, bdf, cap_offset + _AER_UNCORRECTABLE_SEVERITY),
        correctable_mask=_bdf_read(session, bdf, cap_offset + _AER_CORRECTABLE_MASK),
    )


def clear_pci_aer_errors(session: "PciTransport", reported: PciFabricTelemetry) -> None:
    """Acknowledge exactly the active AER flags ``reported`` shows, on every function.

    The status registers are write-one-to-clear, so writing a reading's own flags back
    clears those and nothing else: a flag that latched after the reading was taken has not
    been seen by anyone and stays set, and so do masked flags, which were never reported as
    errors. A path with nothing logged is not written to at all.
    """
    for hop in reported.hops:
        if hop.aer is None:
            continue
        for register, flags in (
            (_AER_UNCORRECTABLE_STATUS, hop.aer.uncorrectable_active),
            (_AER_CORRECTABLE_STATUS, hop.aer.correctable_active),
        ):
            if flags:
                _bdf_write(session, hop.bdf, hop.aer.cap_offset + register, flags)


@dataclass(frozen=True, slots=True)
class _LinkPort:
    """The static link facts of one function: what its PCI Express capability advertises."""

    pcie_cap_offset: int | None = None
    port_type: int | None = None
    slot_implemented: bool = False
    dll_active_reporting: bool = False
    has_link_status_2: bool = False
    max_speed: int = 0
    max_width: int = 0


def _scan_link_port(session: "PciTransport", bdf: PciBdf) -> _LinkPort:
    try:
        cap = _locate_pcie_capability(session, bdf)
    except PciCapabilityError:
        return _LinkPort()
    flags = _bdf_read(session, bdf, cap + _PCIE_CAPABILITIES_OFFSET, size=2)
    lnkcap = _bdf_read(session, bdf, cap + _PCI_PCIE_LINK_CAPABILITIES_OFFSET)
    capability = _decode_link_health(lnkcap, 0)
    raw_port_type = (flags >> _PCIE_PORT_TYPE_SHIFT) & _PCIE_PORT_TYPE_MASK
    port_type = PciePortType.from_pcie(raw_port_type)
    return _LinkPort(
        pcie_cap_offset=cap,
        port_type=raw_port_type if port_type is None else port_type,
        slot_implemented=bool(flags & _PCIE_SLOT_IMPLEMENTED_BIT),
        dll_active_reporting=bool(lnkcap & _PCIE_LNKCAP_DLL_REPORTING_BIT),
        has_link_status_2=(
            (flags & _PCIE_CAPABILITY_VERSION_MASK) >= _PCIE_VERSION_WITH_LINK_STATUS_2
            and cap + _PCIE_LINK_STATUS_2_OFFSET + 2 <= _PCI_EXTENDED_CAPABILITY_START
        ),
        max_speed=capability.max_speed,
        max_width=capability.max_width,
    )


def _read_port_link(
    session: "PciTransport",
    bdf: PciBdf,
    port: _LinkPort | PciHopLayout,
) -> tuple[PciLinkHealth, bool | None] | None:
    """Read one port's negotiated link and whether its data link layer reports active."""
    cap = port.pcie_cap_offset
    if cap is None:
        return None
    lnksta = _bdf_read(session, bdf, cap + _PCI_PCIE_LINK_STATUS_OFFSET, size=2)
    status = _decode_link_health(0, lnksta)
    link = PciLinkHealth(
        current_speed=status.current_speed,
        max_speed=port.max_speed,
        current_width=status.current_width,
        max_width=port.max_width,
    )
    dll_link_active = (
        bool(lnksta & _PCIE_LNKSTA_DLL_ACTIVE_BIT) if port.dll_active_reporting else None
    )
    return link, dll_link_active


def _scan_hop(session: "PciTransport", bdf: PciBdf) -> PciHopLayout | None:
    probed = _probe_function_header(session, bdf)
    if probed is None:
        return None
    identity, header_type = probed
    is_bridge = (header_type & _PCI_HEADER_LAYOUT_MASK) == _PCI_HEADER_TYPE_BRIDGE
    secondary_bus = (_bdf_read(session, bdf, _PCI_PRIMARY_BUS) >> 8) & 0xFF if is_bridge else None

    port = _scan_link_port(session, bdf)

    aer_cap_offset = _find_extended_capability(session, bdf, _AER_CAPABILITY_ID)
    aer_uncorrectable_mask = 0
    aer_uncorrectable_severity = 0
    aer_correctable_mask = 0
    if aer_cap_offset is not None:
        aer_uncorrectable_mask = _bdf_read(session, bdf, aer_cap_offset + _AER_UNCORRECTABLE_MASK)
        aer_uncorrectable_severity = _bdf_read(
            session,
            bdf,
            aer_cap_offset + _AER_UNCORRECTABLE_SEVERITY,
        )
        aer_correctable_mask = _bdf_read(session, bdf, aer_cap_offset + _AER_CORRECTABLE_MASK)

    return PciHopLayout(
        bdf=bdf,
        identity=identity,
        is_bridge=is_bridge,
        secondary_bus=secondary_bus,
        pcie_cap_offset=port.pcie_cap_offset,
        port_type=port.port_type,
        slot_implemented=port.slot_implemented,
        dll_active_reporting=port.dll_active_reporting,
        has_link_status_2=port.has_link_status_2,
        max_speed=port.max_speed,
        max_width=port.max_width,
        aer_cap_offset=aer_cap_offset,
        aer_uncorrectable_mask=aer_uncorrectable_mask,
        aer_uncorrectable_severity=aer_uncorrectable_severity,
        aer_correctable_mask=aer_correctable_mask,
    )


def _scan_known_path(session: "PciTransport", bdfs: tuple[PciBdf, ...]) -> list[PciHopLayout]:
    hops: list[PciHopLayout] = []
    for bdf in bdfs:
        hop = _scan_hop(session, bdf)
        if hop is None:
            break
        hops.append(hop)
    return hops


def _scan_programmed_path(session: "PciTransport") -> list[PciHopLayout]:
    hops: list[PciHopLayout] = []
    bus = 0
    for _depth in range(MAX_PCI_BRIDGE_DEPTH + 1):
        hop = _scan_hop(session, PciBdf(bus, 0, 0))
        if hop is None:
            break
        hops.append(hop)
        if hop.secondary_bus is None or hop.secondary_bus <= bus:
            break
        bus = hop.secondary_bus
    return hops


def _read_rebar_sizes_mib(session: "PciTransport", bdf: PciBdf) -> tuple[RebarBarSize, ...]:
    try:
        controls = _snapshot_rebar_controls(session, bdf)
    except PciCapabilityError:
        return ()
    return tuple(
        RebarBarSize(entry.control.value & 0x7, 1 << ((entry.control.value >> 8) & 0x3F))
        for entry in controls
    )


def scan_pci_fabric(
    session: "PciTransport",
    endpoint_bdf: PciBdf | None = None,
    *,
    bridge_bdfs: tuple[PciBdf, ...] = (),
) -> PciFabricLayout:
    """Walk the capability lists of every function on the path, without writing anything.

    With ``endpoint_bdf`` the path is exactly ``bridge_bdfs`` followed by the endpoint.
    Without it the walk starts at bus 0 and follows bus numbers that are already programmed.
    """
    hops = (
        _scan_programmed_path(session)
        if endpoint_bdf is None
        else _scan_known_path(session, (*bridge_bdfs, endpoint_bdf))
    )
    rebar_sizes_mib = (
        _read_rebar_sizes_mib(session, hops[-1].bdf) if hops and not hops[-1].is_bridge else ()
    )
    return PciFabricLayout(hops=tuple(hops), rebar_sizes_mib=rebar_sizes_mib)


def _read_hop(session: "PciTransport", layout: PciHopLayout) -> PciHopTelemetry:
    link: PciLinkHealth | None = None
    eq_complete: bool | None = None
    dll_link_active: bool | None = None
    presence_detect: bool | None = None
    cap = layout.pcie_cap_offset
    negotiated = _read_port_link(session, layout.bdf, layout)
    if cap is not None and negotiated is not None:
        link, dll_link_active = negotiated
        if layout.has_link_status_2:
            lnksta2 = _bdf_read(session, layout.bdf, cap + _PCIE_LINK_STATUS_2_OFFSET, size=2)
            eq_complete = bool(lnksta2 & _PCIE_LNKSTA2_EQ_COMPLETE_BIT)
        if layout.slot_implemented:
            sltsta = _bdf_read(session, layout.bdf, cap + _PCIE_SLOT_STATUS_OFFSET, size=2)
            presence_detect = bool(sltsta & _PCIE_SLOT_PRESENCE_DETECT_BIT)

    aer: PciAerStatus | None = None
    if layout.aer_cap_offset is not None:
        aer = _read_aer_flags(
            session,
            layout.bdf,
            layout.aer_cap_offset,
            uncorrectable_mask=layout.aer_uncorrectable_mask,
            uncorrectable_severity=layout.aer_uncorrectable_severity,
            correctable_mask=layout.aer_correctable_mask,
        )
    return PciHopTelemetry(
        bdf=layout.bdf,
        identity=layout.identity,
        is_bridge=layout.is_bridge,
        link=link,
        eq_complete=eq_complete,
        dll_link_active=dll_link_active,
        presence_detect=presence_detect,
        aer=aer,
    )


def _slot_hop_index(slot_implemented: "Iterable[bool]", hop_count: int) -> int | None:
    """Pick the port the card plugs into: the first that implements a slot, else the second hop.

    ``slot_implemented`` is consumed lazily, so a caller that reads each flag from the device
    stops reading at the slot.
    """
    for index, implemented in enumerate(slot_implemented):
        if implemented:
            return index
    if hop_count > _DEFAULT_SLOT_HOP_INDEX:
        return _DEFAULT_SLOT_HOP_INDEX
    return None


def _negotiated_slot_link(
    link: PciLinkHealth | None,
    *,
    dll_link_active: bool | None,
    partner: _LinkPort | PciHopLayout | None,
) -> PciLinkHealth | None:
    """Judge the slot port's link against what both of its ends can do."""
    if link is None or dll_link_active is False:
        # Negotiated speed and width are undefined while the data link layer is down.
        return None
    max_speed = link.max_speed
    max_width = link.max_width
    if partner is not None and partner.pcie_cap_offset is not None:
        # A link can only train to what both of its ends support.
        max_speed = min(max_speed, partner.max_speed)
        max_width = min(max_width, partner.max_width)
    return PciLinkHealth(
        current_speed=link.current_speed,
        max_speed=max_speed,
        current_width=link.current_width,
        max_width=max_width,
    )


def _slot_link(
    layout: PciFabricLayout,
    hops: tuple[PciHopTelemetry, ...],
    slot_index: int,
) -> PciLinkHealth | None:
    port = hops[slot_index]
    partner = layout.hops[slot_index + 1] if slot_index + 1 < len(layout.hops) else None
    return _negotiated_slot_link(
        port.link,
        dll_link_active=port.dll_link_active,
        partner=partner,
    )


def _slot_state(
    layout: PciFabricLayout,
    hops: tuple[PciHopTelemetry, ...],
    slot_index: int | None,
) -> SlotState:
    if not hops:
        return SlotState.LINK_DOWN
    if slot_index is not None and hops[slot_index].dll_link_active is False:
        return SlotState.LINK_DOWN
    if layout.endpoint_present:
        return SlotState.ENDPOINT_PRESENT
    last = layout.hops[-1]
    programmed = last.secondary_bus is not None and last.secondary_bus > last.bdf.bus
    if slot_index is None or not programmed:
        return SlotState.UNKNOWN
    return SlotState.NO_ENDPOINT


def read_pci_fabric_telemetry(
    session: "PciTransport",
    endpoint_bdf: PciBdf | None = None,
    *,
    bridge_bdfs: tuple[PciBdf, ...] = (),
    layout: PciFabricLayout | None = None,
) -> PciFabricTelemetry:
    """Read link status, slot state and AER flags for every function on the path.

    Pass the ``layout`` from an earlier ``scan_pci_fabric`` to skip the capability walk.
    """
    if layout is None:
        layout = scan_pci_fabric(session, endpoint_bdf, bridge_bdfs=bridge_bdfs)
    hops = tuple(_read_hop(session, hop) for hop in layout.hops)
    slot_index = _slot_hop_index(
        (hop.slot_implemented for hop in layout.hops),
        len(layout.hops),
    )
    endpoint_link = hops[-1].link if layout.endpoint_present else None
    slot_link = endpoint_link if slot_index is None else _slot_link(layout, hops, slot_index)
    return PciFabricTelemetry(
        hops=hops,
        slot_state=_slot_state(layout, hops, slot_index),
        slot_link=slot_link,
        endpoint_link=endpoint_link,
        rebar_sizes_mib=layout.rebar_sizes_mib,
    )


def read_pci_slot_link_health(
    session: "PciTransport",
    endpoint_bdf: PciBdf,
    *,
    bridge_bdfs: tuple[PciBdf, ...] = (),
) -> PciLinkHealth | None:
    """Read only the link of the slot the card sits in, without scanning the whole path.

    Gives the same answer as ``PciFabricTelemetry.slot_link`` for the same path, from the
    capability lists of just the ports up to the slot and the card's side of that link. None
    means the slot link is down or the slot port has no PCI Express capability.
    """
    path = (*bridge_bdfs, endpoint_bdf)
    ports: dict[int, _LinkPort] = {}

    def port_at(index: int) -> _LinkPort:
        if index not in ports:
            ports[index] = _scan_link_port(session, path[index])
        return ports[index]

    slot_index = _slot_hop_index(
        (port_at(index).slot_implemented for index in range(len(path))),
        len(path),
    )
    if slot_index is None:
        # A card with no port in front of it: its own link is the only link there is.
        own = _read_port_link(session, endpoint_bdf, port_at(len(path) - 1))
        return None if own is None else own[0]
    negotiated = _read_port_link(session, path[slot_index], port_at(slot_index))
    if negotiated is None:
        return None
    link, dll_link_active = negotiated
    partner = port_at(slot_index + 1) if slot_index + 1 < len(path) else None
    return _negotiated_slot_link(link, dll_link_active=dll_link_active, partner=partner)


def read_asm24_bridge_telemetry(
    session: "PciTransport",
    *,
    firmware_version: str,
) -> Asm24BridgeTelemetry | None:
    """Decode the bridge's controller registers, or None when that would be a guess.

    The register meanings are firmware-specific, so anything but a verified build, or a
    transport with no XDATA access, returns None instead of a plausible-looking decode.
    """
    if firmware_version not in VERIFIED_ASM24_FIRMWARE_BUILDS:
        return None
    if not isinstance(session, _XdataReader):
        return None
    ltssm_state = session.xdata_read(_LTSSM_ADDRESS, 1)[0]
    identity = session.xdata_read(_ASM24_IDENTITY_XDATA_ADDR, _ASM24_IDENTITY_SIZE)
    return Asm24BridgeTelemetry(
        firmware_version=firmware_version,
        ltssm_state=ltssm_state,
        link_up=ltssm_state == _LTSSM_LINK_UP,
        bridge_vendor_id=int.from_bytes(identity[0:2], "big"),
        bridge_device_id=int.from_bytes(identity[2:4], "big"),
        dma_fence_counter=session.xdata_read(ASM24_FENCE_XDATA_ADDR, 1)[0],
    )


def _bridge_unavailable_reason(usb_device: "UsbDeviceInfo | None") -> str:
    if usb_device is None:
        return "no USB device identity was given, so the bridge firmware build is unknown"
    firmware_version = usb_device.firmware_version
    if not firmware_version:
        return f"USB product string {usb_device.product!r} does not name a bridge firmware build"
    if firmware_version not in VERIFIED_ASM24_FIRMWARE_BUILDS:
        verified = ", ".join(sorted(VERIFIED_ASM24_FIRMWARE_BUILDS))
        return (
            f"bridge firmware build {firmware_version} has not been verified "
            f"(verified builds: {verified})"
        )
    return "this transport has no access to the bridge's controller registers"


def _bridge_identity_mismatch(
    bridge: Asm24BridgeTelemetry,
    fabric: PciFabricTelemetry,
) -> str | None:
    """Say why ``bridge`` cannot be trusted, or None when its identity checks out.

    The identity register must name the chip that answers as the first function on the
    path. If it does not, the registers are not where this build was verified to have
    them, and the rest of the snapshot would be a guess.
    """
    if not fabric.hops:
        return None
    first = fabric.hops[0]
    if (bridge.bridge_vendor_id, bridge.bridge_device_id) == (
        first.identity.vendor_id,
        first.identity.device_id,
    ):
        return None
    return (
        f"the bridge's identity register reads {bridge.bridge_vendor_id:04x}:"
        f"{bridge.bridge_device_id:04x}, but its PCI function {first.bdf} reports "
        f"{first.identity.vendor_id:04x}:{first.identity.device_id:04x}, so its registers "
        "were not decoded"
    )


def read_chestnut_dock_telemetry(
    session: "PciTransport",
    *,
    endpoint: "PciEndpoint | None" = None,
    usb_device: "UsbDeviceInfo | None" = None,
    layout: PciFabricLayout | None = None,
) -> ChestnutDockTelemetry:
    """Read everything the dock can report from a transport alone.

    ``endpoint`` pins the path to the one that was enumerated; without it the walk follows
    whatever bus numbers are already programmed, which is how an empty slot is inspected.
    """
    if endpoint is None:
        fabric = read_pci_fabric_telemetry(session, layout=layout)
    else:
        fabric = read_pci_fabric_telemetry(
            session,
            endpoint.bdf,
            bridge_bdfs=endpoint.bridge_bdfs,
            layout=layout,
        )
    bridge = (
        None
        if usb_device is None
        else read_asm24_bridge_telemetry(session, firmware_version=usb_device.firmware_version)
    )
    if bridge is None:
        unavailable = _bridge_unavailable_reason(usb_device)
    else:
        unavailable = _bridge_identity_mismatch(bridge, fabric)
        if unavailable is not None:
            bridge = None
    return ChestnutDockTelemetry(
        usb=usb_device,
        bridge=bridge,
        fabric=fabric,
        bridge_unavailable_reason=unavailable,
    )


__all__ = [
    "VERIFIED_ASM24_FIRMWARE_BUILDS",
    "Asm24BridgeTelemetry",
    "ChestnutDockTelemetry",
    "PciAerCorrectable",
    "PciAerStatus",
    "PciAerUncorrectable",
    "PciFabricLayout",
    "PciFabricTelemetry",
    "PciHopLayout",
    "PciHopTelemetry",
    "PciePortType",
    "RebarBarSize",
    "SlotState",
    "clear_pci_aer_errors",
    "read_asm24_bridge_telemetry",
    "read_chestnut_dock_telemetry",
    "read_pci_aer_status",
    "read_pci_fabric_telemetry",
    "read_pci_slot_link_health",
    "scan_pci_fabric",
]
