"""Register-level access to an NVIDIA card for its boot over the dock.

Only the registers and fields the boot touches are defined here, by hand, with the names
NVIDIA's open-gpu-kernel-modules (570.190) gives them. Everything goes through the USB
session: each BAR0 register as one single-dword request on the control pipe
(``pcie_peek_u32``, ``pcie_poke_u32``), settings as configuration reads and writes. The bulk
pipes carry only large transfers made while the dock has nothing armed. Every wait is
bounded by an ``NvDeadline`` and fails naming the stage it was in and what the card last
answered.

Nothing here reads the card's serial number or GPU UUID.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Protocol

from chestnut_pci.errors import ChestnutError
from chestnut_pci.pci import PciBarInfo, PciBdf
from chestnut_pci.usb_session import (
    ASM24_CQ_DMA_BASE,
    DEFAULT_PCIE_QUIET_S,
    ReadableBuffer,
)

NVIDIA_VENDOR_ID: Final = 0x10DE

# Chip identity and state -------------------------------------------------------------------
NV_PMC_BOOT_0: Final = 0x000000
NV_PMC_BOOT_42: Final = 0x000A00
# NV_PMC_BOOT_42's architecture field, by the family names TinyGrad's driver uses:
# Ampere (RTX 30), Ada (RTX 40), Blackwell (RTX 50).
NV_FAMILIES: Final = {0x17: "GA1", 0x19: "AD1", 0x1B: "GB2"}
NV_PFB_PRI_MMU_WPR2_ADDR_HI: Final = 0x1FA828
NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_PRIV_LEVEL_MASK: Final = 0x118128
NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_0: Final = 0x118234
NV_PGC6_AON_SECURE_SCRATCH_GROUP_42: Final = 0x1183A4  # the card's memory in MB
NV_PGC6_BSI_SECURE_SCRATCH_14: Final = 0x1180F8
BOOT_STAGE_3_HANDOFF: Final = 1 << 26
NV_PFB_NISO_FLUSH_SYSMEM_ADDR: Final = 0x100C10
NV_PFB_NISO_FLUSH_SYSMEM_ADDR_HI: Final = 0x100C40
NV_PGSP_QUEUE_HEAD_0: Final = 0x110C00
VBIOS_ROM_BAR0_OFFSET: Final = 0x300000

# The interrupt that releases a read of the dock's memory -----------------------------------
DOCK_TRIGGER_BUS: Final = ASM24_CQ_DMA_BASE + 0x0C
INTERRUPT_VECTOR: Final = 129
_LEAF, _BIT = divmod(INTERRUPT_VECTOR, 32)
INTR_LEAF_STATUS: Final = 0xB81000 + 4 * _LEAF
INTR_LEAF_ENABLE_SET: Final = 0xB81200 + 4 * _LEAF
INTR_LEAF_ENABLE_CLEAR: Final = 0xB81400 + 4 * _LEAF
INTR_TOP_ENABLE_SET: Final = 0xB81608
INTR_TOP_ENABLE_CLEAR: Final = 0xB81610
INTR_LEAF_TRIGGER: Final = 0xB81640
MSI_REARM: Final = 0x088704

# Configuration space -----------------------------------------------------------------------
PCI_VENDOR_DEVICE: Final = 0x00
PCI_COMMAND: Final = 0x04
PCI_COMMAND_MASTER: Final = 1 << 2
PCI_REVISION: Final = 0x08
PCI_SUBSYSTEM: Final = 0x2C
PCI_CAPABILITY_LIST: Final = 0x34
PCI_BRIDGE_CONTROL: Final = 0x3E
BRIDGE_SECONDARY_BUS_RESET: Final = 0x40
CAP_ID_MSI: Final = 0x05
CAP_ID_EXPRESS: Final = 0x10
EXPRESS_DEVICE_CAPABILITIES_2: Final = 0x24
EXPRESS_DEVICE_CONTROL_2: Final = 0x28
COMPLETION_TIMEOUT_DISABLE: Final = 1 << 4
EXT_CAP_ID_AER: Final = 0x0001
AER_UNCORRECTABLE_STATUS: Final = 0x04
_EXTENDED_CAPABILITIES = 0x100
_MSI_CONTROL, _MSI_ADDRESS, _MSI_ADDRESS_HI, _MSI_DATA = 0x2, 0x4, 0x8, 0xC
_MSI_ENABLE = 0x1
_CAPABILITY_HOPS = 48
U32_MASK: Final = 0xFFFFFFFF


class NvBootStage(StrEnum):
    CARD_SETUP = "card setup"
    DOCK_LAYOUT = "dock layout"
    FIRST_LOADER = "first loader"
    SECOND_LOADER = "second loader"
    STREAMING_IMAGE = "streaming image"
    WAITING_FOR_FIRMWARE = "waiting for firmware"
    FIRMWARE_READY = "firmware ready"
    REQUEST = "firmware request"
    CLOSING = "closing"
    RESET = "card reset"


class NvBootError(ChestnutError):
    """An NVIDIA boot step failed. ``stage`` names the step; ``detail`` what the card said."""

    def __init__(self, stage: NvBootStage, detail: str) -> None:
        self.stage = stage
        self.detail = detail
        super().__init__(f"NVIDIA boot, {stage}: {detail}")


class NvBootRefusedError(NvBootError):
    """The card cannot be booted as it is: another chip, or a loader has already run on it."""


class NvBootTimeoutError(NvBootError):
    """A stage did not complete, or a reply did not come, within the time allowed."""


class NvDockUnresponsiveError(NvBootError):
    """The dock answers nothing, not even its own root bridge: it must be power-cycled."""


class NvCloseInterruptedError(NvBootError):
    """A Ctrl-C stopped part of putting the card back; every step was then finished anyway.

    The card was reset and answers. It is an error only so that the interruption is reported
    (a tool exits with a failing status), never taken for a clean close nor for a broken one.
    """


class NvGspRequestError(NvBootError):
    """The firmware answered a request with a failure."""


class NvCardEndpoint(Protocol):
    """What the boot needs to know of the card's place on the bus."""

    @property
    def bdf(self) -> PciBdf: ...

    @property
    def bridge_bdfs(self) -> tuple[PciBdf, ...]: ...

    def bar(self, bar_index: int) -> PciBarInfo: ...


class NvBootSession(Protocol):
    """The session operations the boot uses: card access, the dock's memory and its streaming."""

    @property
    def sram_pending_slots(self) -> int: ...

    @property
    def pcie_reply_owed(self) -> bool: ...

    @property
    def sram_read_armed(self) -> int: ...

    def pcie_peek_u32(self, address: int) -> int: ...

    def pcie_poke_u32(self, address: int, value: int) -> None: ...

    def pcie_mem_read(self, address: int, size: int) -> bytes: ...

    def pcie_mem_write(self, address: int, data: ReadableBuffer) -> None: ...

    def pci_config_read(
        self, bus: int, device: int, function: int, offset: int, size: int = 4
    ) -> int: ...

    def pci_config_write(  # noqa: PLR0913, PLR0917 - the session's own signature
        self, bus: int, device: int, function: int, offset: int, value: int, size: int = 4
    ) -> None: ...

    def xdata_read(self, address: int, size: int) -> bytes: ...

    def sram_write(self, data: ReadableBuffer, *, slot_start: int = 0) -> None: ...

    def sram_arm(self, slot_start: int, slots: int) -> None: ...

    def sram_fill(self, data: ReadableBuffer) -> None: ...

    def sram_read_released_by(
        self, size: int, release: Callable[[], None], *, timeout_ms: int
    ) -> bytes: ...

    def pcie_mem_read32_or_silence(
        self, address: int, *, quiet_s: float = DEFAULT_PCIE_QUIET_S
    ) -> int | None: ...

    def pci_config_read_or_silence(
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        *,
        quiet_s: float = DEFAULT_PCIE_QUIET_S,
    ) -> int | None: ...

    def pcie_settle(self, *, tries: int = 5) -> int | None: ...


class NvDeadline:
    """The time a stage has left, and the stage a timeout is reported against."""

    def __init__(
        self, seconds: float, stage: NvBootStage, *, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._clock = clock
        self.seconds = seconds
        self.stage = stage
        self._end = clock() + seconds

    def restart(self, seconds: float, stage: NvBootStage) -> None:
        self.seconds, self.stage = seconds, stage
        self._end = self._clock() + seconds

    def check(self, what: str) -> None:
        """Raise ``NvBootTimeoutError`` naming ``what`` if the time is up."""
        if self._clock() > self._end:
            msg = f"{what} (gave up after {self.seconds:g} s)"
            raise NvBootTimeoutError(self.stage, msg)


@dataclass(frozen=True, slots=True)
class NvCardIdentity:
    boot0: int
    boot42: int
    pci_ids: int
    pci_subsystem_ids: int
    pci_revision: int

    @property
    def device_id(self) -> int:
        return self.pci_ids >> 16

    @property
    def family(self) -> str | None:
        """``GA1``, ``AD1`` or ``GB2``, read from the chip; None for an older or unknown one."""
        if self.pci_ids & 0xFFFF != NVIDIA_VENDOR_ID:
            return None
        return NV_FAMILIES.get((self.boot42 >> 24) & 0x3F)


class NvCard:
    """BAR0 registers and configuration space of the card, through the session."""

    def __init__(
        self,
        session: NvBootSession,
        endpoint: NvCardEndpoint,
        deadline: NvDeadline,
        *,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.session = session
        self.endpoint = endpoint
        self.bdf = endpoint.bdf
        self.bar0 = endpoint.bar(0).base
        self.deadline = deadline
        self.sleep = sleep
        self.chip_id = 0  # NV_PMC_BOOT_0, read by ``identity``

    # -- registers ---------------------------------------------------------------------------
    def read(self, register: int) -> int:
        """Read one register: a single request on the control pipe, never the bulk pipe.

        Registers are read and written while dock slots are armed (starting the booter, the
        stream's gates) and inside the release of a read of the dock's memory; then the bulk
        pipes belong to those arms, and the session refuses any transfer on them.
        """
        return self.session.pcie_peek_u32(self.bar0 + register)

    def write(self, register: int, value: int) -> None:
        """Write one register: a single posted request on the control pipe."""
        self.session.pcie_poke_u32(self.bar0 + register, value & U32_MASK)

    def modify(self, register: int, clear: int, set_bits: int) -> None:
        self.write(register, (self.read(register) & ~clear) | set_bits)

    def poll(self, register: int, done: Callable[[int], bool], what: str) -> int:
        """Read ``register`` until ``done(value)``; raise naming ``what`` when time runs out."""
        while True:
            value = self.read(register)
            if done(value):
                return value
            self.deadline.check(f"{what}; register 0x{register:06X} last read 0x{value:08X}")

    # -- configuration space -----------------------------------------------------------------
    def config_read(self, offset: int, size: int = 4) -> int:
        bdf = self.bdf
        return self.session.pci_config_read(bdf.bus, bdf.device, bdf.function, offset, size)

    def config_write(self, offset: int, value: int, size: int = 4) -> None:
        bdf = self.bdf
        self.session.pci_config_write(bdf.bus, bdf.device, bdf.function, offset, value, size)

    def find_capability(self, cap_id: int) -> int:
        """Return the offset of capability ``cap_id``, or 0 if the card has none."""
        pointer = self.config_read(PCI_CAPABILITY_LIST, 1)
        for _ in range(_CAPABILITY_HOPS):
            if not pointer:
                return 0
            if self.config_read(pointer, 1) == cap_id:
                return pointer
            pointer = self.config_read(pointer + 1, 1)
        return 0

    def find_extended_capability(self, cap_id: int) -> int:
        """Return the offset of extended capability ``cap_id``, or 0 if the card has none."""
        offset = _EXTENDED_CAPABILITIES
        for _ in range(_CAPABILITY_HOPS):
            if not offset:
                return 0
            header = self.config_read(offset)
            if header & 0xFFFF == cap_id:
                return offset
            offset = header >> 20
        return 0

    def identity(self) -> NvCardIdentity:
        self.chip_id = self.read(NV_PMC_BOOT_0)
        return NvCardIdentity(
            boot0=self.chip_id,
            boot42=self.read(NV_PMC_BOOT_42),
            pci_ids=self.config_read(PCI_VENDOR_DEVICE),
            pci_subsystem_ids=self.config_read(PCI_SUBSYSTEM),
            pci_revision=self.config_read(PCI_REVISION, 1),
        )


class CompletionTimeout:
    """The card's completion-timeout setting, switched off for the boot and put back after."""

    def __init__(self, card: NvCard, stage: NvBootStage) -> None:
        self.card = card
        self.express = card.find_capability(CAP_ID_EXPRESS)
        if not self.express:
            msg = "the card has no PCI Express capability"
            raise NvBootRefusedError(stage, msg)
        self.original: int | None = None

    def switch_off(self, stage: NvBootStage) -> None:
        card, control = self.card, self.express + EXPRESS_DEVICE_CONTROL_2
        supported = card.config_read(self.express + EXPRESS_DEVICE_CAPABILITIES_2)
        if not supported & COMPLETION_TIMEOUT_DISABLE:
            msg = f"the card cannot switch its completion timeout off (0x{supported:08X})"
            raise NvBootRefusedError(stage, msg)
        original = card.config_read(control, 2)
        self.original = original
        card.config_write(control, original | COMPLETION_TIMEOUT_DISABLE, 2)
        now = card.config_read(control, 2)
        if not now & COMPLETION_TIMEOUT_DISABLE:
            msg = f"the completion timeout stayed on (device control 2 reads 0x{now:04X})"
            raise NvBootError(stage, msg)

    def restore(self) -> None:
        if self.original is None:
            return
        self.card.config_write(self.express + EXPRESS_DEVICE_CONTROL_2, self.original, 2)
        self.original = None


class DockInterrupt:
    """The card's software interrupt, aimed at the dock's trigger address.

    The dock sends an armed read of its memory only after the card writes the trigger
    address; a message-signalled interrupt raised by the host makes the card do that write.
    """

    def __init__(self, card: NvCard, stage: NvBootStage) -> None:
        self.card = card
        self.msi = card.find_capability(CAP_ID_MSI)
        if not self.msi:
            msg = "the card has no message-signalled interrupt capability"
            raise NvBootRefusedError(stage, msg)
        self.routed = False

    def _enable(self, *, on: bool) -> None:
        control = self.msi + _MSI_CONTROL
        value = self.card.config_read(control, 2)
        self.card.config_write(control, value | _MSI_ENABLE if on else value & ~_MSI_ENABLE, 2)

    def route(self) -> None:
        card = self.card
        self._enable(on=False)
        card.config_write(self.msi + _MSI_ADDRESS, DOCK_TRIGGER_BUS)
        card.config_write(self.msi + _MSI_ADDRESS_HI, 0)
        card.config_write(self.msi + _MSI_DATA, 0, 2)
        self._enable(on=True)
        card.write(INTR_TOP_ENABLE_CLEAR, U32_MASK)
        card.write(INTR_LEAF_ENABLE_CLEAR, U32_MASK)
        card.write(INTR_LEAF_STATUS, 1 << _BIT)
        card.write(INTR_LEAF_ENABLE_SET, 1 << _BIT)
        card.write(INTR_TOP_ENABLE_SET, 1 << (_LEAF // 2))
        self.routed = True

    def raise_once(self) -> None:
        self.card.write(INTR_LEAF_TRIGGER, INTERRUPT_VECTOR)

    def acknowledge(self) -> None:
        self.card.write(INTR_LEAF_STATUS, 1 << _BIT)
        self.card.write(MSI_REARM, 0)

    def off(self) -> None:
        if not self.routed:
            return
        self.card.write(INTR_LEAF_ENABLE_CLEAR, 1 << _BIT)
        self._enable(on=False)
        self.routed = False
