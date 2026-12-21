"""What a boot reports: where it is while it runs, and how its image stream went.

``NvBootProgress`` is what the ``progress`` callback hears (``chestnut-smi``'s status line);
``NvStreamReport`` is counted by ``NvStreamCount`` while the image streams through the ring.
"""

from collections.abc import Callable
from dataclasses import dataclass

from chestnut_runtime.nv_card import NvBootStage

PERCENT = 100


@dataclass(frozen=True, slots=True)
class NvBootProgress:
    """Where a boot is: the stage, how far through it (0..1) where that is known, the attempt."""

    stage: NvBootStage
    fraction: float | None = None
    attempt: int = 1

    @property
    def text(self) -> str:
        """The status line: the stage, the percentage where known, the attempt after the first."""
        shown = str(self.stage)
        if self.fraction is not None:
            shown += f" {round(self.fraction * PERCENT)} %"
        return shown if self.attempt == 1 else f"{shown} (attempt {self.attempt})"


@dataclass(frozen=True, slots=True)
class NvStreamReport:
    """How the image stream went, for the hardware run to print.

    ``gates_silent`` counts gates known by the card's silence (the reader held, its answer
    owed), ``gates_seen`` gates known by the reader's registers. ``longest_gap_s`` is the
    longest time between two gates and ``longest_gap_gate`` the gate it ended at.
    ``first_logged_error`` is the first non-zero error status the card reported during the
    stream, if any. The SEC2 mailbox and processor control are read right after the stream.
    """

    slots: int
    sent: int
    gates: int
    gates_silent: int
    gates_seen: int
    longest_gap_s: float
    longest_gap_gate: int
    seconds: float
    first_logged_error: int | None
    sec2_mailbox_after: int
    sec2_cpuctl_after: int

    def summary(self) -> str:
        """Return the report as one line."""
        logged = "none" if self.first_logged_error is None else f"0x{self.first_logged_error:08X}"
        return (
            f"image stream: {self.sent} of {self.slots} slots in {self.seconds:.1f} s; "
            f"gates {self.gates}: known by the card's silence {self.gates_silent}, by its "
            f"registers {self.gates_seen}; longest gap {self.longest_gap_s * 1000:.0f} ms "
            f"before gate {self.longest_gap_gate}; errors the card logged: {logged}; "
            f"right after: SEC2 mailbox 0x{self.sec2_mailbox_after:08X}, "
            f"processor control 0x{self.sec2_cpuctl_after:08X}"
        )


ProgressCallback = Callable[[NvBootProgress], None]


class NvStreamCount:
    """What ``NvStreamReport`` reports, counted while the stream runs."""

    def __init__(self, slots: int, clock: Callable[[], float]) -> None:
        self.slots, self.clock = slots, clock
        self.sent = self.gates = self.silent = self.seen = 0
        self.longest_gap, self.longest_gap_gate = 0.0, 0
        self.first_logged: int | None = None
        # Whether the reply owed at a gate is for the error-status read (and not for one of
        # the reader's registers, whose contents are no error).
        self.owed_is_errors = False
        self.began = clock()
        self.last_gate = 0.0
        self.percent = -1

    def gate(self, gate: int) -> None:
        now = self.clock()
        if self.gates and now - self.last_gate > self.longest_gap:
            self.longest_gap, self.longest_gap_gate = now - self.last_gate, gate
        self.last_gate = now
        self.gates += 1

    def logged(self, value: int | None) -> None:
        if value is not None and value != 0 and self.first_logged is None:
            self.first_logged = value

    def report(self, mailbox: int, cpuctl: int) -> NvStreamReport:
        return NvStreamReport(
            slots=self.slots,
            sent=self.sent,
            gates=self.gates,
            gates_silent=self.silent,
            gates_seen=self.seen,
            longest_gap_s=self.longest_gap,
            longest_gap_gate=self.longest_gap_gate,
            seconds=self.clock() - self.began,
            first_logged_error=self.first_logged,
            sec2_mailbox_after=mailbox,
            sec2_cpuctl_after=cpuctl,
        )
