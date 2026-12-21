import math
import time
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from chestnut_pci.errors import ChestnutError
from chestnut_pci.usb_session import ASM24_SRAM_SLOT_SIZE

if TYPE_CHECKING:
    from collections.abc import Callable

_MIN_RING_SLOTS = 2
_LOOKS_TO_SEE_A_GATE = 2


class ReaderStoppedError(ChestnutError):
    """The card's reader halted before the whole stream had been sent."""


class GateNotSeenError(ChestnutError):
    """The reader was not seen at a gate: the host no longer knows where the reader is."""


class GateSighting(StrEnum):
    SILENT = "silent"
    """The card gave no answer: the reader is held at the gate and the answer is still owed."""
    SEEN = "seen"
    """The reader's registers showed a copy in progress inside the gate's slot twice running."""


@dataclass(frozen=True, slots=True)
class ReaderPosition:
    """What the card's reader shows: a copy in progress, its base and offset, and whether halted.

    ``base`` and ``offset`` are bus addresses as the reader reports them; either ``base`` or
    ``base + offset`` may name the slot being copied.
    """

    busy: bool
    base: int
    offset: int
    halted: bool


def stream_through_ring(  # noqa: PLR0913 - six independent callbacks and sizes, all keyword-only past two
    total: int,
    ring: int,
    *,
    arm: "Callable[[int], None]",
    send: "Callable[[int], None]",
    wait_for_gate: "Callable[[int], None]",
    start: "Callable[[], None]",
) -> None:
    """Feed ``total`` stream slots through a ring of ``ring`` dock slots.

    The dock holds a card's read of a slot that is armed for a host write but has no data yet,
    and releases it when the data arrives. So the last armed slot is always left without data:
    a gate. Once the reader is held there it has read everything before it, and those ring
    positions can be armed for the next part of the stream. Only then is the gate's data sent.

    ``arm``, ``send`` and ``wait_for_gate`` take the stream slot number; the ring position is that
    number modulo ``ring``. ``start`` runs once, after the first ring is armed and before any data
    is sent. Every slot is armed and sent exactly once, in order, and a ring position is armed
    again only after the reader has been held at a later gate.
    """
    if isinstance(total, bool) or not isinstance(total, int) or total < 0:
        msg = f"stream total must be a nonnegative int, got {total!r}"
        raise ValueError(msg)
    if isinstance(ring, bool) or not isinstance(ring, int) or ring < _MIN_RING_SLOTS:
        msg = f"the ring needs at least two slots (one is the gate), got {ring!r}"
        raise ValueError(msg)
    armed = min(ring, total)
    for slot in range(armed):
        arm(slot)
    start()
    sent = armed if armed == total else armed - 1
    for slot in range(sent):
        send(slot)
    while armed < total:
        wait_for_gate(sent)
        newly_armed = min(sent + ring, total)
        for slot in range(armed, newly_armed):
            arm(slot)
        armed = newly_armed
        stop = armed if armed == total else armed - 1
        for slot in range(sent, stop):
            send(slot)
        sent = stop


def _require_positive_seconds(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        msg = f"{name} must be a number of seconds, got {type(value).__name__}"
        raise TypeError(msg)
    if not math.isfinite(value) or value <= 0:
        msg = f"{name} must be a positive, finite number of seconds, got {value!r}"
        raise ValueError(msg)
    return float(value)


class GatePacer:
    """Decides when the reader is held at a gate, and never goes on by guesswork.

    ``look`` returns the reader's position, or None when the card gave no answer. Either of two
    things means held:

    * the card gives no answer: while the reader waits for data, the dock answers no other
      request to the card. The answer is then still owed (``pending``) and ``released`` collects
      it with ``settle`` once the gate's data has been sent;
    * the reader shows a copy in progress inside the gate's slot, twice running.

    If neither shows within the time allowed, ``wait`` raises ``GateNotSeenError``: data sent on
    a guess could be read as the wrong data.
    """

    def __init__(  # noqa: PLR0913 - two callbacks, two limits, a slot size and a clock
        self,
        look: "Callable[[], ReaderPosition | None]",
        settle: "Callable[[], int | None]",
        *,
        first_wait_s: float,
        wait_s: float,
        slot_size: int = ASM24_SRAM_SLOT_SIZE,
        clock: "Callable[[], float]" = time.monotonic,
    ) -> None:
        self._look = look
        self._settle = settle
        self._clock = clock
        self.first_wait_s = _require_positive_seconds(first_wait_s, "first_wait_s")
        self.wait_s = _require_positive_seconds(wait_s, "wait_s")
        if isinstance(slot_size, bool) or not isinstance(slot_size, int) or slot_size <= 0:
            msg = f"slot_size must be a positive int, got {slot_size!r}"
            raise ValueError(msg)
        self.slot_size = slot_size
        self.gates = 0
        self.pending = False
        self.last: ReaderPosition | None = None
        self.owed_value: int | None = None

    def wait(self, gate: int) -> GateSighting:
        """Wait at the gate whose slot starts at bus address ``gate``."""
        limit = self.wait_s if self.gates else self.first_wait_s
        self.gates += 1
        began = self._clock()
        hits = 0
        while True:
            position = self._look()
            self.last = position
            if position is None:
                self.pending = True
                return GateSighting.SILENT
            if position.halted:
                msg = f"the reader halted while the host waited at the gate at 0x{gate:X}"
                raise ReaderStoppedError(msg)
            end = gate + self.slot_size
            at_gate = gate <= position.base < end or gate <= position.base + position.offset < end
            hits = hits + 1 if position.busy and at_gate else 0
            if hits >= _LOOKS_TO_SEE_A_GATE:
                return GateSighting.SEEN
            if self._clock() - began > limit:
                msg = (
                    f"the reader was not seen at the gate at 0x{gate:X} within {limit:g} s "
                    f"(base 0x{position.base:X}, offset 0x{position.offset:X}, "
                    f"copy in progress {position.busy})"
                )
                raise GateNotSeenError(msg)

    def released(self) -> None:
        """Collect the answer the card still owes, if any, once the gate's data has been sent."""
        if not self.pending:
            return
        self.pending = False
        value = self._settle()
        if value is None:
            msg = (
                "the card still gives no answer after its gate's data was sent: "
                "it is held somewhere else"
            )
            raise GateNotSeenError(msg)
        self.owed_value = value


__all__ = [
    "GateNotSeenError",
    "GatePacer",
    "GateSighting",
    "ReaderPosition",
    "ReaderStoppedError",
    "stream_through_ring",
]
