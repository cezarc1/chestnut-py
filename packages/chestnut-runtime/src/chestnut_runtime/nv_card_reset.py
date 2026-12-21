"""Putting the card back after a boot: release the dock, put its settings back, reset it.

``put_card_back`` runs every step even after a Ctrl-C or an error in an earlier one, and the
reset through the card's bridge (``secondary_bus_reset``) always releases the bridge's reset bit.
The native boot's close (``nv_gsp.NvGsp.close``) and ``NvContext``'s share it.
"""

import time
from collections.abc import Callable, Sequence
from typing import Final

from chestnut_pci.errors import ChestnutError
from chestnut_pci.pci import PciBdf
from chestnut_runtime.nv_boot_shared import held_read, release_dock
from chestnut_runtime.nv_card import (
    BRIDGE_SECONDARY_BUS_RESET,
    NVIDIA_VENDOR_ID,
    PCI_BRIDGE_CONTROL,
    NvBootError,
    NvBootSession,
    NvBootStage,
    NvCardEndpoint,
    NvCloseInterruptedError,
    NvDockUnresponsiveError,
)

# How many times putting the card back starts the reset, if a Ctrl-C stops it: two Ctrl-C
# (a terminal sends one to the whole process group, a launcher may pass on another) still
# leave one reset to run to its end.
_RESET_TRIES: Final = 3


def secondary_bus_reset(
    session: NvBootSession,
    endpoint: NvCardEndpoint,
    *,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    answer_within_s: float = 5.0,
) -> None:
    """Reset the card through the bridge above it and wait until it answers again.

    The card forgets its BARs and every setting: open it again before using it.
    """
    stage = NvBootStage.RESET
    if not endpoint.bridge_bdfs:
        msg = "no bridge above the card to reset it through"
        raise NvBootError(stage, msg)
    if session.pcie_reply_owed or session.sram_pending_slots:
        msg = (
            "the dock still owes the card's reply or waits for data "
            f"({session.sram_pending_slots} slots armed): the reset could not be sent"
        )
        raise NvBootError(stage, msg)
    bridge = endpoint.bridge_bdfs[-1]
    where = (bridge.bus, bridge.device, bridge.function)
    control = session.pci_config_read(*where, PCI_BRIDGE_CONTROL, 2)
    try:
        session.pci_config_write(
            *where, PCI_BRIDGE_CONTROL, control | BRIDGE_SECONDARY_BUS_RESET, 2
        )
        sleep(0.2)
    finally:
        # Whatever stopped the reset (a Ctrl-C included), the bus is never left held in reset
        # with the link down. ``control`` is cleared of the bit even if an earlier, stopped
        # reset left it set.
        session.pci_config_write(
            *where, PCI_BRIDGE_CONTROL, control & ~BRIDGE_SECONDARY_BUS_RESET, 2
        )
    sleep(0.5)
    card = endpoint.bdf
    end = clock() + answer_within_s
    vendor = 0xFFFF
    while True:
        try:
            vendor = session.pci_config_read(card.bus, card.device, card.function, 0, 2)
        except ChestnutError:
            vendor = 0xFFFF
        if vendor == NVIDIA_VENDOR_ID:
            return
        if clock() > end:
            msg = f"the card did not answer within {answer_within_s:g} s (vendor 0x{vendor:04X})"
            raise NvBootError(stage, msg)
        sleep(0.05)


def put_card_back(
    session: NvBootSession,
    endpoint: NvCardEndpoint,
    settings: Sequence[Callable[[], None]],
    *,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> list[tuple[NvBootStage, BaseException]]:
    """Release the dock, run ``settings`` (each puts one back), reset the card; return what failed.

    Every step is tried, even after a Ctrl-C or an error in an earlier one, unless the dock
    then no longer answers its own root bridge: nothing more is sent. A read of the dock left
    armed stops it before anything is sent. A Ctrl-C is returned once the card is reset; one
    that stops the reset itself is returned as a failure that says the card was not reset, so
    the caller can never take it for a clean close. ``NvContext`` shares it (no settings: a
    TinyGrad boot changes nothing outside the card).
    """
    failures: list[tuple[NvBootStage, BaseException]] = []
    if (held := held_read(session)) is not None:
        # A second attempt would fail at its first bulk read too. Nothing more is sent.
        msg = f"{held}. The card's settings were not put back and the card at {endpoint.bdf} "
        error = NvDockUnresponsiveError(NvBootStage.CLOSING, msg + "was not reset")
        failures.append((NvBootStage.CLOSING, error))
        return failures
    steps: list[tuple[NvBootStage, Callable[[], None]]] = [
        (NvBootStage.CLOSING, lambda: release_dock(session)),
        *((NvBootStage.CLOSING, setting) for setting in settings),
        (
            NvBootStage.RESET,
            lambda: secondary_bus_reset(session, endpoint, sleep=sleep, clock=clock),
        ),
    ]
    interrupted: BaseException | None = None
    for stage, step in steps:
        stop, dead = _run_step(session, endpoint, stage, step, failures)
        interrupted = interrupted or stop
        if dead:
            return failures
    if interrupted is not None and not failures:
        failures.append((NvBootStage.CLOSING, _close_interrupted(endpoint, interrupted)))
    elif interrupted is not None:
        failures.append((NvBootStage.CLOSING, interrupted))
    return failures


def _run_step(
    session: NvBootSession,
    endpoint: NvCardEndpoint,
    stage: NvBootStage,
    step: Callable[[], None],
    failures: list[tuple[NvBootStage, BaseException]],
) -> tuple[BaseException | None, bool]:
    """Run one step of putting the card back; return what interrupted it, and if the dock died.

    A Ctrl-C stops one step, never the close: the reset, which must not be left half done,
    is started again from its beginning, up to ``_RESET_TRIES`` times.
    """
    tries = _RESET_TRIES if stage is NvBootStage.RESET else 1
    interrupted: BaseException | None = None
    for attempt in range(1, tries + 1):
        try:
            step()
        except Exception as error:  # noqa: BLE001 - every step is tried; reported by the caller
            failures.append((stage, error))
            if isinstance(error, ChestnutError) and not _dock_answers(session, endpoint):
                # Nothing more is sent: every request to a dock in this state fails, and a
                # reset half sent could leave it worse.
                failures.append((NvBootStage.CLOSING, _dock_unresponsive(endpoint)))
                return interrupted, True
        except BaseException as stop:  # noqa: BLE001 - a Ctrl-C must not skip the reset
            interrupted = interrupted or stop
            if attempt < tries:
                continue
            if stage is NvBootStage.RESET:
                failures.append((stage, _reset_interrupted(endpoint, stop)))
        break
    return interrupted, False


def _dock_answers(session: NvBootSession, endpoint: NvCardEndpoint) -> bool:
    """Whether the dock still answers a configuration read of its own root bridge."""
    if session.pcie_reply_owed:
        return False  # the dock answers nothing else until the held reply comes
    root = endpoint.bridge_bdfs[0] if endpoint.bridge_bdfs else PciBdf(0, 0, 0)
    try:
        vendor = session.pci_config_read(root.bus, root.device, root.function, 0, 2)
    except ChestnutError:
        return False
    return vendor not in {0, 0xFFFF}


def _dock_unresponsive(endpoint: NvCardEndpoint) -> NvDockUnresponsiveError:
    root = endpoint.bridge_bdfs[0] if endpoint.bridge_bdfs else PciBdf(0, 0, 0)
    msg = (
        f"the dock answers nothing, not even its own root bridge {root}: power-cycle the dock "
        "(switch its power off and on) before using it again. The card's settings were not "
        "put back and it was not reset"
    )
    return NvDockUnresponsiveError(NvBootStage.CLOSING, msg)


def _close_interrupted(endpoint: NvCardEndpoint, stop: BaseException) -> NvCloseInterruptedError:
    msg = (
        f"{type(stop).__name__} stopped putting the card back; every step was then finished "
        f"and the card at {endpoint.bdf} was reset"
    )
    error = NvCloseInterruptedError(NvBootStage.CLOSING, msg)
    error.__cause__ = stop
    return error


def _reset_interrupted(endpoint: NvCardEndpoint, stop: BaseException) -> NvBootError:
    # A reset stopped this often may have left the card, or the link to it, in any state, and
    # running a tool again cannot be promised to recover it.
    msg = (
        f"the card at {endpoint.bdf} was not reset: {type(stop).__name__} stopped the reset "
        f"{_RESET_TRIES} times, so it may still be running its firmware, or its link may be "
        "down. Power-cycle the dock (switch its power off and on) before using it again"
    )
    error = NvBootError(NvBootStage.RESET, msg)
    error.__cause__ = stop
    return error


def put_back_error(failures: list[tuple[NvBootStage, BaseException]]) -> NvBootError:
    stage, first = failures[0]
    if isinstance(first, NvCloseInterruptedError) and len(failures) == 1:
        return first  # nothing failed: the close was interrupted, and finished
    shown = "; ".join(f"{s}: {type(e).__name__}: {e}" for s, e in failures)
    dead = [e for _s, e in failures if isinstance(e, NvDockUnresponsiveError)]
    if dead:
        error: NvBootError = dead[0]
        error.add_note(f"putting the card back: {shown}")
    else:
        error = NvBootError(stage, f"the card could not be put back: {shown}")
    error.__cause__ = first
    return error
