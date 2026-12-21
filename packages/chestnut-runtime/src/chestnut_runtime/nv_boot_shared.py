"""What both boots of the card do around the dock, so neither keeps its own copy.

Read the dock's memory through the card's interrupt and release whatever is still armed, check
the dock's layout arrived whole, find where the booter's reader is during the image stream, and
refuse a card that cannot be booted as it is. ``nv_boot.boot_nv_gsp`` (the native boot) and
``nv_tg_boot.boot_nv_tinygrad`` (TinyGrad's) both use them.
"""

from collections.abc import Callable
from typing import Final

from chestnut_pci.sram_ring import ReaderPosition
from chestnut_runtime.nv_card import (
    AER_UNCORRECTABLE_STATUS,
    NV_PFB_PRI_MMU_WPR2_ADDR_HI,
    DockInterrupt,
    NvBootError,
    NvBootRefusedError,
    NvBootSession,
    NvBootStage,
    NvCard,
    NvCardEndpoint,
    NvCardIdentity,
    NvDockUnresponsiveError,
)
from chestnut_runtime.nv_dock_layout import DOCK_BYTES, QUEUE_BYTES, SLOT, NvDockMemory
from chestnut_runtime.nv_falcon import (
    CPUCTL_HALTED,
    DMATRFCMD_IDLE,
    FALCON_CPUCTL,
    FALCON_DMATRFBASE,
    FALCON_DMATRFCMD,
    FALCON_DMATRFFBOFFS,
    SEC2_FALCON,
)

DEFAULT_DEADLINE_S: Final = 15.0
FIRST_GATE_WAIT_S: Final = 10.0  # the booter checks its signature and reads the small items first
GATE_WAIT_S: Final = 5.0
STATUS_READ_TIMEOUT_MS: Final = 1000
WHOLE_DOCK_READ_TIMEOUT_MS: Final = 5000


class NvCardNeedsResetError(NvBootRefusedError):
    """A loader has already run on the card since its last reset.

    ``card_reset`` is set by ``NvContext.on`` once the refused open has itself reset the card
    and freed the lock clean: what ``NvMemoryContext.open`` reads to open it once more.
    """

    card_reset: bool = False


def read_dock(session: NvBootSession, interrupt: DockInterrupt, size: int) -> bytes:
    """Read ``size`` bytes of the dock's memory from offset 0, released by the card's interrupt."""
    timeout = STATUS_READ_TIMEOUT_MS if size <= QUEUE_BYTES else WHOLE_DOCK_READ_TIMEOUT_MS
    data = session.sram_read_released_by(size, interrupt.raise_once, timeout_ms=timeout)
    interrupt.acknowledge()
    return data


def held_read(session: NvBootSession) -> str | None:
    """Say why nothing more may be sent, if a read of the dock's memory is still armed; else None.

    Every caller raises it as its own error and sends nothing: the dock may hold that read, and
    anything sent could be taken for its release (design, "My calls" 7).
    """
    if not (armed := session.sram_read_armed):
        return None
    return (
        f"a read of {armed} bytes of the dock's memory timed out and is still armed: the dock "
        "may hold it, and anything sent could be taken for its release, so nothing more is "
        "sent: power-cycle the dock (switch its power off and on) before using it again"
    )


def release_dock(session: NvBootSession) -> None:
    """Send filler to every slot still armed and collect a reply still owed.

    The card can be reset only after this. A read of the dock that is still armed is refused
    with nothing sent (``held_read``).
    """
    if (held := held_read(session)) is not None:
        raise NvDockUnresponsiveError(NvBootStage.CLOSING, held)
    while session.sram_pending_slots:
        session.sram_fill(bytes(SLOT))
    if session.pcie_reply_owed and session.pcie_settle() is None:
        msg = "the card still owes a reply after every armed slot was filled"
        raise NvBootError(NvBootStage.CLOSING, msg)


# The families let in by PCI ID whose boot is not built yet, and what each still needs.
_NOT_BOOTED_YET: Final = {
    "GA1": (
        "an Ampere card (RTX 30 series) needs NVIDIA's ga102 loaders and sm_86 kernels, which "
        "this boot does not carry yet"
    ),
    "GB2": (
        "a Blackwell card (RTX 50 series) boots through FSP and runs sm_120 kernels, which "
        "this boot does not do through the dock's memory yet"
    ),
}


def refuse_unbootable(card: NvCard) -> NvCardIdentity:
    """Refuse a card this boot cannot start, or that a loader has run on since its last reset.

    Ada cards (the RTX 40 series) boot: they share the tested RTX 4090's loaders, firmware
    signature and kernel target. An Ampere or Blackwell card is told what its boot still needs;
    any other chip is told it is none of the three. Only reads: nothing is written to a card
    that is refused.
    """
    stage = NvBootStage.CARD_SETUP
    identity = card.identity()
    ids = f"(PCI IDs 0x{identity.pci_ids:08X}, boot 0x{identity.boot0:08X}/0x{identity.boot42:08X})"
    if identity.family is None:
        raise NvBootRefusedError(stage, f"the card is not an Ampere, Ada or Blackwell chip {ids}")
    if (missing := _NOT_BOOTED_YET.get(identity.family)) is not None:
        raise NvBootRefusedError(stage, f"{missing} {ids}")
    wpr2 = card.read(NV_PFB_PRI_MMU_WPR2_ADDR_HI)
    if wpr2:
        msg = f"a loader has already run on the card (WPR2 0x{wpr2:08X}): reset it first"
        raise NvCardNeedsResetError(stage, msg)
    return identity


def check_dock_layout(
    session: NvBootSession, interrupt: DockInterrupt, memory: NvDockMemory
) -> None:
    """Read the 512 KB back through the card's interrupt and compare it with what was written."""
    interrupt.route()
    try:
        arrived = read_dock(session, interrupt, DOCK_BYTES)
    finally:
        interrupt.off()
    wanted = memory.host_copy()
    if arrived != wanted:
        first = next(i for i in range(DOCK_BYTES) if arrived[i] != wanted[i])
        msg = f"the dock's memory differs from what was written, first at 0x{first:05X}"
        raise NvBootError(NvBootStage.DOCK_LAYOUT, msg)


def booter_position(
    session: NvBootSession,
    endpoint: NvCardEndpoint,
    aer: int,
    status_seen: Callable[[int], None] | None = None,
) -> ReaderPosition | None:
    """Where the booter's reader is, or None if the card gave no answer (it is held at a gate).

    With an AER capability at ``aer``, the card's uncorrectable error status is asked first, so
    the answer owed at a gate is usually that read; ``status_seen`` hears it when it comes.
    """
    bdf, bar0 = endpoint.bdf, endpoint.bar(0).base
    if aer:
        status = session.pci_config_read_or_silence(
            bdf.bus, bdf.device, bdf.function, aer + AER_UNCORRECTABLE_STATUS
        )
        if status is None:
            return None
        if status_seen is not None:
            status_seen(status)
    values = []
    for register in (FALCON_DMATRFBASE, FALCON_DMATRFFBOFFS, FALCON_DMATRFCMD, FALCON_CPUCTL):
        value = session.pcie_mem_read32_or_silence(bar0 + SEC2_FALCON + register)
        if value is None:
            return None
        values.append(value)
    base, offset, command, cpuctl = values
    return ReaderPosition(
        busy=not command & DMATRFCMD_IDLE,
        base=base << 8,
        offset=offset,
        halted=bool(cpuctl & CPUCTL_HALTED),
    )
