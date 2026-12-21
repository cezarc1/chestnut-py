from dataclasses import dataclass, field

from typing_extensions import override

from chestnut_pci import PcieCompletionError
from chestnut_pci.pci import PciBdf
from tests.unit.runtime import StubPciTransport

UNSUPPORTED_REQUEST = 0b001
PCIE_CAP = 0x80
AER_CAP = 0x100
REBAR_CAP = 0x200
ASM_VENDOR = 0x1B21
ASM_DEVICE = 0x2464
AMD_VENDOR = 0x1002
NVIDIA_VENDOR = 0x10DE
ADVISORY_NON_FATAL = 0x2000
PORT_UPSTREAM = 5
PORT_DOWNSTREAM = 6
PORT_ENDPOINT = 0
RW1C_OFFSETS = (AER_CAP + 0x04, AER_CAP + 0x10)
AMD_BRIDGES = (PciBdf(0, 0, 0), PciBdf(1, 0, 0), PciBdf(2, 0, 0), PciBdf(3, 0, 0))
AMD_ENDPOINT = PciBdf(4, 0, 0)


def put(config: bytearray, offset: int, value: int, size: int) -> None:
    config[offset : offset + size] = value.to_bytes(size, "little")


@dataclass
class SimConfigFabric(StubPciTransport):
    """Config space for device 0 function 0 on each bus; every other function is absent."""

    functions: dict[int, bytearray] = field(default_factory=dict)
    reads: list[tuple[int, int, int]] = field(default_factory=list)
    writes: list[tuple[int, int, int, int]] = field(default_factory=list)

    @override
    def pci_config_read(
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        size: int = 4,
    ) -> int:
        self.reads.append((bus, offset, size))
        if device or function or bus not in self.functions:
            raise PcieCompletionError(UNSUPPORTED_REQUEST)
        return int.from_bytes(self.functions[bus][offset : offset + size], "little")

    @override
    def pci_config_write(
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        value: int,
        size: int = 4,
    ) -> None:
        self.writes.append((bus, offset, value, size))
        if device or function or bus not in self.functions:
            raise PcieCompletionError(UNSUPPORTED_REQUEST)
        config = self.functions[bus]
        if offset in RW1C_OFFSETS:
            current = int.from_bytes(config[offset : offset + size], "little")
            put(config, offset, current & ~value, size)
            return
        put(config, offset, value, size)


@dataclass
class SimAsm24Fabric(SimConfigFabric):
    xdata: dict[int, bytes] = field(default_factory=dict)

    def xdata_read(self, address: int, size: int) -> bytes:
        return self.xdata[address][:size]


def add_hop(  # noqa: PLR0913
    fabric: SimConfigFabric,
    bus: int,
    *,
    vendor_id: int,
    device_id: int,
    secondary_bus: int | None,
    cap: tuple[int, int],
    sta: tuple[int, int],
    port_type: int,
    slot: bool = False,
    presence: bool = False,
    dll_active: bool | None = None,
    eq_complete: bool = True,
    aer: bool = True,
    corr_status: int = 0,
    corr_mask: int = 0,
    uncorr_status: int = 0,
    uncorr_mask: int = 0,
) -> bytearray:
    config = bytearray(4096)
    is_bridge = secondary_bus is not None
    put(config, 0x00, vendor_id | (device_id << 16), 4)
    put(config, 0x08, (0x060400 if is_bridge else 0x030000) << 8, 4)
    config[0x0E] = 0x01 if is_bridge else 0x00
    if secondary_bus is not None:
        put(config, 0x18, bus | (secondary_bus << 8) | (0xFF << 16), 4)
    config[0x34] = PCIE_CAP
    config[PCIE_CAP] = 0x10
    put(config, PCIE_CAP + 0x02, 0x2 | (port_type << 4) | (int(slot) << 8), 2)
    dll_reporting = dll_active is not None
    put(
        config,
        PCIE_CAP + 0x0C,
        cap[0] | (cap[1] << 4) | (int(dll_reporting) << 20),
        4,
    )
    put(config, PCIE_CAP + 0x12, sta[0] | (sta[1] << 4) | (int(bool(dll_active)) << 13), 2)
    put(config, PCIE_CAP + 0x1A, int(presence) << 6, 2)
    put(config, PCIE_CAP + 0x32, int(eq_complete) << 1, 2)
    if aer:
        put(config, AER_CAP, 0x0001 | (1 << 16), 4)
        put(config, AER_CAP + 0x04, uncorr_status, 4)
        put(config, AER_CAP + 0x08, uncorr_mask, 4)
        put(config, AER_CAP + 0x0C, 0x0046_2030, 4)
        put(config, AER_CAP + 0x10, corr_status, 4)
        put(config, AER_CAP + 0x14, corr_mask, 4)
        for index in range(4):
            put(config, AER_CAP + 0x1C + 4 * index, 0xA000_0000 | index, 4)
    fabric.functions[bus] = config
    return config


def amd_five_hop_fabric() -> SimAsm24Fabric:
    """Build the RX 9060 topology recorded on the rig: dock ports, Navi switch, endpoint."""
    fabric = SimAsm24Fabric(
        xdata={
            0xB450: bytes((0x78, 0x01, 0x01, 0x01)),
            0xB410: bytes((0x1B, 0x21, 0x24, 0x64)) + bytes(12),
            0xA800: bytes((0x19, 0x00, 0x00, 0x00)),
        },
    )
    add_hop(
        fabric,
        0,
        vendor_id=ASM_VENDOR,
        device_id=ASM_DEVICE,
        secondary_bus=1,
        cap=(1, 1),
        sta=(1, 1),
        port_type=PORT_UPSTREAM,
        eq_complete=False,
        corr_status=ADVISORY_NON_FATAL,
        corr_mask=0xE000,
        uncorr_mask=0x0040_0000,
    )
    add_hop(
        fabric,
        1,
        vendor_id=ASM_VENDOR,
        device_id=ASM_DEVICE,
        secondary_bus=2,
        cap=(3, 4),
        sta=(3, 2),
        port_type=PORT_DOWNSTREAM,
        slot=True,
        presence=True,
        dll_active=True,
        corr_status=ADVISORY_NON_FATAL,
        corr_mask=0xE000,
        uncorr_mask=0x0040_0000,
    )
    add_hop(
        fabric,
        2,
        vendor_id=AMD_VENDOR,
        device_id=0x1478,
        secondary_bus=3,
        cap=(5, 16),
        sta=(3, 2),
        port_type=PORT_UPSTREAM,
        corr_status=ADVISORY_NON_FATAL,
        corr_mask=0xE000,
        uncorr_mask=0x0040_0000,
    )
    add_hop(
        fabric,
        3,
        vendor_id=AMD_VENDOR,
        device_id=0x1479,
        secondary_bus=4,
        cap=(5, 16),
        sta=(5, 16),
        port_type=PORT_DOWNSTREAM,
        dll_active=True,
        eq_complete=False,
        corr_mask=ADVISORY_NON_FATAL,
    )
    endpoint = add_hop(
        fabric,
        4,
        vendor_id=AMD_VENDOR,
        device_id=0x7590,
        secondary_bus=None,
        cap=(5, 16),
        sta=(5, 16),
        port_type=PORT_ENDPOINT,
        eq_complete=False,
        corr_mask=ADVISORY_NON_FATAL,
    )
    put(endpoint, AER_CAP, 0x0001 | (1 << 16) | (REBAR_CAP << 20), 4)
    put(endpoint, REBAR_CAP, 0x0015 | (1 << 16), 4)
    put(endpoint, 0x10, 0x0000_000C, 4)
    put(endpoint, 0x18, 0x0000_000C, 4)
    put(endpoint, REBAR_CAP + 0x04, 0x000F_FFF0, 4)
    put(endpoint, REBAR_CAP + 0x08, 0 | (2 << 5) | (14 << 8), 4)
    put(endpoint, REBAR_CAP + 0x0C, 0x0000_0FF0, 4)
    put(endpoint, REBAR_CAP + 0x10, 2 | (2 << 5) | (8 << 8), 4)
    return fabric


def direct_three_hop_fabric(
    *,
    endpoint: tuple[int, int] = (NVIDIA_VENDOR, 0x2684),
) -> SimConfigFabric:
    """Build a card with no on-die switch: dock ports, then the endpoint itself."""
    fabric = SimConfigFabric()
    add_hop(
        fabric,
        0,
        vendor_id=ASM_VENDOR,
        device_id=ASM_DEVICE,
        secondary_bus=1,
        cap=(1, 1),
        sta=(1, 1),
        port_type=PORT_UPSTREAM,
    )
    add_hop(
        fabric,
        1,
        vendor_id=ASM_VENDOR,
        device_id=ASM_DEVICE,
        secondary_bus=2,
        cap=(3, 4),
        sta=(3, 4),
        port_type=PORT_DOWNSTREAM,
        slot=True,
        presence=True,
        dll_active=True,
    )
    add_hop(
        fabric,
        2,
        vendor_id=endpoint[0],
        device_id=endpoint[1],
        secondary_bus=None,
        cap=(4, 16),
        sta=(3, 4),
        port_type=PORT_ENDPOINT,
    )
    return fabric


@dataclass
class SimDockSession(SimAsm24Fabric):
    """A fabric opened as a USB session, which whoever opened it closes."""

    closed: bool = False
    link_checks: int = 0

    @override
    def close(self) -> None:
        self.closed = True

    @override
    def verify_link(self) -> None:
        self.link_checks += 1


def healthy_dock_session() -> SimDockSession:
    """Build a dock with an AMD card in its slot at the slot's full link, opened as a session."""
    return SimDockSession(
        functions=direct_three_hop_fabric(endpoint=(AMD_VENDOR, 0x7590)).functions,
        xdata=dict(amd_five_hop_fabric().xdata),
    )


def nvidia_rtx4090_dock_session(device_id: int = 0x2684) -> SimDockSession:
    """Build the dock as it read with an RTX 4090 in its slot, opened as a session.

    The probe on the rig found the two dock ports at buses 0 and 1, already numbered, and
    the card at 0000:02:00.0: 0x10DE:0x2684 revision 0xA1, class 0x030000, a second
    function (its audio, which this config space does not model), BAR0 a 32-bit memory BAR,
    BAR1 and BAR3 64-bit prefetchable, BAR5 an I/O BAR, trained at Gen3 x2 in a Gen3 x4 slot.
    ``device_id`` puts another NVIDIA card in its place.
    """
    fabric = direct_three_hop_fabric(endpoint=(NVIDIA_VENDOR, device_id))
    put(fabric.functions[1], PCIE_CAP + 0x12, 3 | (2 << 4) | (1 << 13), 2)
    card = fabric.functions[2]
    put(card, PCIE_CAP + 0x12, 3 | (2 << 4), 2)
    put(card, 0x08, (0x030000 << 8) | 0xA1, 4)
    card[0x0E] = 0x80
    for bar, flags in ((0, 0x0), (1, 0xC), (3, 0xC), (5, 0x1)):
        put(card, 0x10 + 4 * bar, flags, 4)
    return SimDockSession(functions=fabric.functions, xdata=dict(amd_five_hop_fabric().xdata))
