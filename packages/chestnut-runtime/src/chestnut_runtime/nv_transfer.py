"""Uploads and downloads between the Mac and the card's memory, through six slots of the dock.

The memory window (``NvCompute.poke`` and ``peek``) moves 2 to 3.5 MB/s. Here data moves in
rounds of up to 96 KB through dock slots 20 to 25, which the card's copy engine reaches through a
mapping of system memory in our page tables, marked uncached (design, "What the card taught us"):

* upload: arm the slots the round needs and send it to them (one control request, one bulk OUT:
  nothing stays armed), then start the round's copy into card memory;
* download: start the round's copy into the slots, then read the dock from offset 0 to the ring's
  end, released by the card's interrupt (``NvTgCard.read_dock``), and keep the slots. A read that
  started at slot 20 stayed armed in the dock until it was power-cycled.

Each round's copy ends by releasing a semaphore, flushed first; the next round starts only when
``NvCompute.wait`` has read that value on the control pipe, so the card never reads a slot the Mac
is refilling, nor the Mac one the card is writing. One whole round at a time beat two overlapped
halves on the card (127 against 77 MB/s up). The copies are staged 256 at a time on the copy
channel while nothing is armed; a round then costs two control writes to start. Before round 1
and then at most once a second, nothing armed, ``NvCompute.check`` reads the card's temperature
(published once a second) and the firmware's status queue is drained; ``upload_checked`` leaves
round 1's to its caller, which keeps the same once-a-second clock (``nv_queue``'s flushes).

Ported from the spike's ``compute/xfer/xfer_core.py``, which moved 1 GiB each way on the card at
131 MB/s up and 38 to 48 MB/s down.
"""

import time
from typing import Final

from chestnut_pci.errors import ChestnutError
from chestnut_runtime.nv_boot_shared import held_read
from chestnut_runtime.nv_compute import (
    ENTRIES,
    SETUP_TIMEOUT_S,
    NvCompute,
    NvLaunchError,
    hi_lo,
    nvm,
)
from chestnut_runtime.nv_dock_layout import PAGE, SLOT, dock_bus
from chestnut_runtime.nv_tg_requests import drain_status_queue
from chestnut_runtime.nv_tinygrad import load

_g = load("tinygrad.runtime.autogen.nv_570")
_memory = load("tinygrad.runtime.support.memory")

# The running firmware appends event records at dock 0x40000-0x4F000 (slots 16 to 19) and the
# queues' page table starts at 0x68000: only slots 20 to 25 stay untouched (spike logs
# xfer-20261219-212554 and -212731).
RING_FIRST_SLOT: Final = 20
RING_SLOTS: Final = 6
ROUND_BYTES: Final = RING_SLOTS * SLOT  # 0x18000
_RING_AT: Final = RING_FIRST_SLOT * SLOT
_RING_END: Final = _RING_AT + ROUND_BYTES  # a download round reads the dock from 0 to here
BATCH_ROUNDS: Final = 256  # copies staged at once (the spike's)
ROUND_TIMEOUT_S = 10.0  # the spike's
CHECK_EVERY_S: Final = 1.0  # the firmware publishes its readings once a second
_COPY: Final = 4  # the copy engine's subchannel (TinyGrad's)
# LAUNCH_DMA: a non-pipelined, pitch-linear copy between virtual addresses; and a one-word
# semaphore release after a flush (TinyGrad's nv_flags; a test checks both).
LAUNCH_COPY: Final = 0x182
LAUNCH_RELEASE: Final = 0xC
_BOUND: Final = 0xB1AD  # the value released once the copy engine is bound


class NvTransferError(RuntimeError):
    pass


def _copy(src: int, dst: int, nbytes: int) -> list[int]:
    return (
        nvm(_COPY, _g.NVC6B5_OFFSET_IN_UPPER, *hi_lo(src), *hi_lo(dst))
        + nvm(_COPY, _g.NVC6B5_LINE_LENGTH_IN, nbytes)
        + nvm(_COPY, _g.NVC6B5_LAUNCH_DMA, LAUNCH_COPY)
    )


def _release(va: int, value: int) -> list[int]:
    semaphore = nvm(_COPY, _g.NVC6B5_SET_SEMAPHORE_A, *hi_lo(va), value)
    return semaphore + nvm(_COPY, _g.NVC6B5_LAUNCH_DMA, LAUNCH_RELEASE)


class NvTransfer:
    """The dock's ring mapped for the copy engine, and transfers through it, one round at a time."""

    def __init__(self, compute: NvCompute) -> None:
        self._compute, self._card, self._channel = compute, compute.card, compute.copy_channel
        self._checked_at = float("-inf")
        self._usable()
        mm = self._card.nvdev.mm
        self._ring_va = int(mm.alloc_vaddr(ROUND_BYTES, PAGE))
        ring = [(dock_bus(_RING_AT), ROUND_BYTES)]
        mm.map_range(self._ring_va, ROUND_BYTES, ring, aspace=_memory.AddrSpace.SYS, uncached=True)
        what = "binding the copy engine"
        try:
            done = compute.semaphore()
            # TinyGrad binds the copy class with the compute class's method name (both are 0)
            bind = nvm(_COPY, _g.NVC6C0_SET_OBJECT, int(self._card.nvdev.gsp.dma_class))
            compute.submit(self._channel, bind + _release(done, _BOUND))
            compute.wait(done, _BOUND, what, SETUP_TIMEOUT_S)
        except (ChestnutError, NvLaunchError) as error:
            raise self._failure(what, error) from error

    def upload(self, va: int, data: bytes | memoryview) -> None:
        """Copy ``data`` (at least 1 byte) to card memory at virtual address ``va``."""
        self._move(va, memoryview(data).cast("B"), up=True)

    def upload_checked(self, va: int, data: bytes) -> None:
        """``upload``, for a caller that has checked the card within the last second.

        ``nv_queue``'s launch blocks: a flush checks the card at most once a second on
        ``NvContext``'s clock, and a 512 KB read of the dock per flush (about 1.3 ms) would be a
        third of it. Later rounds, if any, are checked as ``upload``'s are.
        """
        self._move(va, memoryview(data).cast("B"), up=True, checked=True)

    def download(self, va: int, out: memoryview) -> None:
        """Fill ``out`` (at least 1 byte, writable) from card memory at virtual address ``va``."""
        if out.readonly:
            msg = f"a download of {out.nbytes} bytes at 0x{va:X} needs a writable buffer"
            raise TypeError(msg)
        self._move(va, memoryview(out).cast("B"), up=False)

    def _held(self) -> NvTransferError | None:
        held = held_read(self._card.session)
        return None if held is None else NvTransferError(held)

    def _usable(self) -> None:
        if (held := self._held()) is not None:
            raise held

    def _failure(self, what: str, error: Exception) -> NvTransferError:
        return self._held() or NvTransferError(f"{what}: {error}")

    def _move(self, va: int, view: memoryview, *, up: bool, checked: bool = False) -> None:
        if not view:
            msg = f"a transfer of 0 bytes at 0x{va:X}: nothing to move"
            raise ValueError(msg)
        self._usable()
        rounds = [(at, min(ROUND_BYTES, len(view) - at)) for at in range(0, len(view), ROUND_BYTES)]
        done = staged_to = 0
        for number, (at, size) in enumerate(rounds, 1):
            due = time.monotonic() - self._checked_at >= CHECK_EVERY_S
            if (number == 1 and not checked) or (number > 1 and due):
                self._check()  # before round 1 writes anything, then at most once a second
            what = f"{'upload' if up else 'download'} round {number} of {len(rounds)}"
            try:
                if number == 1:
                    done = self._compute.semaphore()
                if number > staged_to:
                    staged_to = self._stage(va, rounds, number, done, up=up)
                if up:
                    self._fill(view[at : at + size])
                self._compute.run(self._channel)
                self._compute.wait(done, number, what, ROUND_TIMEOUT_S)
                if not up:
                    dock = self._card.read_dock(_RING_END)  # from offset 0, as every read
                    view[at : at + size] = dock[_RING_AT : _RING_AT + size]
            except (ChestnutError, NvLaunchError) as error:
                raise self._failure(what, error) from error

    def _stage(
        self, va: int, rounds: list[tuple[int, int]], first: int, done: int, *, up: bool
    ) -> int:
        """Stage the copies of the next rounds from round ``first`` on; return the last one's."""
        room = ENTRIES - self._channel.put % ENTRIES
        batch = rounds[first - 1 : first - 1 + min(BATCH_ROUNDS, room)]
        self._compute.stage(
            self._channel,
            [
                (_copy(self._ring_va, va + at, size) if up else _copy(va + at, self._ring_va, size))
                + _release(done, first + i)
                for i, (at, size) in enumerate(batch)
            ],
        )
        return first - 1 + len(batch)

    def _fill(self, data: memoryview) -> None:
        """Arm the round's slots and send it to them at once: the dock holds nothing armed after."""
        slots = -(-len(data) // SLOT)
        session = self._card.session
        session.sram_arm(RING_FIRST_SLOT, slots)
        session.sram_fill(
            data if len(data) == slots * SLOT else bytes(data).ljust(slots * SLOT, b"\0")
        )

    def _check(self) -> None:
        """Check the card's health and drain the firmware's queue, with nothing armed.

        This is a transfer's one health check (``NvContext`` checks the card itself only for what
        goes through the memory window), and it raises what the memory window's would:
        ``NvCompute.check``'s ``NvLaunchError``, the drain's ``NvGspRequestError``, the session's
        own error, except that a dock read it left held says to power-cycle the dock.
        """
        try:
            self._compute.check()  # on the bus, below 80 C, its readings still moving
            drain_status_queue(self._card)  # raises on an error the firmware reports
        except ChestnutError as error:
            if (held := self._held()) is not None:
                raise held from error
            raise
        self._checked_at = time.monotonic()
