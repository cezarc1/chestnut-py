"""The RTX 4090 in the dock as one object: open, allocate, write, read, launch, always reset.

``NvContext.open`` holds the card as ``chestnut-smi`` does (``nv_telemetry_card.hold_rtx_4090``:
the lock, the dock, the card refused unless it is the RTX 4090), boots it with TinyGrad's driver
(``nv_tg_boot``, about 7 s) and sets compute and the transfer ring up (``nv_compute``,
``nv_transfer``, about 16 s). ``close``, however it is reached, fills any dock slot a stopped
transfer left armed, resets the card through its bridge (which always releases the bridge's
reset bit) and hands the lock back: the card is reset after every boot (design, "What the card
taught us"). Launches queue (``nv_queue``): ``enqueue`` sends nothing but a kernel's first
upload, ``flush`` sends every queued launch as one chain and waits for the last, and ``launch``
is the two. Whatever reads or writes card memory a launch may use, or unmaps it, flushes first:
``read_va``, ``read_va_into``, ``write_va``, ``free``, ``synchronize`` and ``close``; so does the
65th ``enqueue``. Every other call returns once its work is done on the card. Before anything is
sent:

* a span must lie wholly inside one allocation (an unmapped address was never tried on the
  card; a mapped wrong one would be written silently);
* ``read_va_into`` takes only a writable, contiguous buffer;
* a dock read left armed stops everything: nothing more is sent, not even the reset, and the
  lock is left marked; only a power-cycle of the dock helps (design, "My calls" 7);
* ``NvCompute.check`` stops work if the card left the bus, is at 80 C or more, or its firmware
  stopped publishing readings. A read checks before every window span (a ring transfer checks
  before its first round, ``NvTransfer``); an enqueue, a flush or a window write checks when a
  second has passed since the last check, as a ring transfer checks between its rounds: the
  firmware publishes the readings once a second, and the check is a 512 KB read of the dock
  (about 1.3 ms, 44% of a launch alone). A flush is still finished only when its last launch's
  own completion value is in card memory, and a card that must be reset refuses every call
  (``NvCompute.usable``).

A context still open when the interpreter exits is closed then (``_close_live_contexts``, as
``MemoryContext``'s are): its queued launches dropped, since nobody can read their results, then
``close``. The reset rule must not depend on the caller: PyTorch's lazy first use never closes
the context it opens. Only the process that opened a context closes it: a forked child never
resets its parent's card.
"""

import atexit
import math
import os
import threading
import time
import warnings
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Final, Self
from weakref import WeakSet

from chestnut_pci import PciEndpoint
from chestnut_pci.usb import discover_usb_devices
from chestnut_pci.usb_session import ReadableBuffer, UsbSession, WritableBuffer
from chestnut_runtime.gpu_telemetry import DeviceTelemetry
from chestnut_runtime.nv_boot_shared import NvCardNeedsResetError, held_read
from chestnut_runtime.nv_card import NvDockUnresponsiveError
from chestnut_runtime.nv_card_names import nv_card_name
from chestnut_runtime.nv_card_reset import put_back_error, put_card_back
from chestnut_runtime.nv_kernels import NvKernelSource
from chestnut_runtime.nv_launch import LAUNCH_TIMEOUT_S, Block, NvLauncher
from chestnut_runtime.nv_queue import NvQueue
from chestnut_runtime.nv_telemetry import nv_gpu_telemetry
from chestnut_runtime.nv_telemetry_card import HeldRtx4090, hold_rtx_4090, let_go
from chestnut_runtime.nv_tg_boot import boot_nv_tinygrad
from chestnut_runtime.nv_tg_card import NvTgCard
from chestnut_runtime.nv_tg_requests import read_telemetry
from chestnut_runtime.nv_transfer import CHECK_EVERY_S, NvTransfer

if TYPE_CHECKING:
    from chestnut_runtime.nv_compute import NvAlloc

# Below a page, the memory window's few requests cost less than a ring round's arm, fill, copy
# and wait; from a page up the ring moves data at its speed (``nv_transfer``).
WINDOW_BELOW: Final = 0x1000
_CARD: Final = "the NVIDIA card"
# A card left booted by a process that never closed it is refused by the boot (it reads the
# protected region and sends nothing), and this open's failure path then resets it.
_REFUSED_BOOTED: Final = "this open reset the card as it let it go: open it again, and it boots"


class NvContextError(RuntimeError):
    """The context is closed, or the dock holds a read and must be power-cycled."""


def _refuse_timeout(timeout: float) -> None:
    """Refuse a launch timeout that is not a positive, finite number of seconds."""
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        msg = f"timeout must be a number of seconds, got {timeout!r}"
        raise TypeError(msg)
    if not (math.isfinite(timeout) and timeout > 0):
        msg = f"timeout must be a positive, finite number of seconds, got {timeout!r}"
        raise ValueError(msg)


class NvContext:
    """The booted RTX 4090: card memory, kernels, telemetry, and the reset that ends it.

    No lock: one caller at a time. PyTorch reaches it only through ``NvMemoryContext``'s lock.
    """

    _card: NvTgCard
    _compute: NvLauncher
    _transfer: NvTransfer
    _queue: NvQueue

    def __init__(self, held: HeldRtx4090) -> None:
        self._lock, self._session, self._endpoint = held.lock, held.session, held.endpoint
        # The serial number stays out of every reading handed on (it names the user's dock).
        usb = held.dock.usb
        self._dock = (
            held.dock if usb is None else replace(held.dock, usb=replace(usb, serial_number=""))
        )
        # Each allocation by its address, with the bytes asked for (the mapping is whole pages).
        self._allocations: dict[int, tuple[NvAlloc, int]] = {}
        self._checked_at = float("-inf")  # the last health check that passed
        self._closed = False
        self._owner_pid = os.getpid()  # who may close it at exit

    @classmethod
    def open(cls, *, timeout: float = LAUNCH_TIMEOUT_S) -> "NvContext":
        """Hold the first dock's RTX 4090, boot it and set compute and transfers up.

        ``timeout`` is how long a flush waits for its last launch's completion value, from its
        doorbell, in seconds: a flush of 64 waits for all 64. A value that is not a number, not
        finite or not positive is refused before the dock is looked for.
        """
        _refuse_timeout(timeout)
        devices = discover_usb_devices()
        if not devices:
            msg = "no Chestnut dock is connected"
            raise NvContextError(msg)
        return cls.on(hold_rtx_4090(devices[0]), timeout=timeout)

    @classmethod
    def on(cls, held: HeldRtx4090, *, timeout: float = LAUNCH_TIMEOUT_S) -> "NvContext":
        """Boot the held card and set it up; on any failure, reset it and let it go first."""
        try:
            _refuse_timeout(timeout)
            context = cls(held)
            context._card = boot_nv_tinygrad(held.session, held.endpoint)
            context._compute = NvLauncher(context._card, timeout_s=timeout)
            context._transfer = NvTransfer(context._compute)
            context._queue = NvQueue(context._compute, context._transfer)
            with _live_lock:
                _live.add(context)
        except BaseException as failure:
            try:
                let_go(held.lock, _closing(held.session, held.endpoint), clean=True)
            except BaseException as cleanup:  # noqa: BLE001 - the first failure is the one raised
                failure.add_note(f"closing after it: {type(cleanup).__name__}: {cleanup}")
            else:
                if isinstance(failure, NvCardNeedsResetError):  # the boot's words say reset
                    failure.card_reset = True
                    failure.add_note(_REFUSED_BOOTED)
            raise
        return context

    @property
    def device_name(self) -> str:
        """The card's retail name, as ``chestnut-smi`` shows it."""
        return nv_card_name(self._endpoint.identity.device_id)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, kind: type[BaseException] | None, *_exc: object) -> None:
        """``close``; if the body raised, drop what is queued first (``discard``).

        Its error is the one to hear, and the reset should not wait for up to 64 launches, and
        their timeout, whose results nobody will read. A body that ends normally flushes.
        """
        if kind is not None:
            self.discard()
        self.close()

    def discard(self) -> None:
        """Drop every queued launch, sending nothing."""
        self._queue.discard()

    # -- memory --------------------------------------------------------------------------------
    def allocate(self, nbytes: int) -> int:
        """Contiguous card memory of ``nbytes`` (at least 1); return its virtual address.

        The address is in the range AMD's contexts use (``nv_compute.DATA_BASE``), so the AMD
        modules' validators accept specs built on it.
        """
        self._open()
        made = self._compute.alloc_data(nbytes)  # refuses 0 or fewer bytes, sending nothing
        self._allocations[made.va] = made, nbytes
        return made.va

    def free(self, va: int) -> None:
        self._open()
        if va not in self._allocations:
            msg = f"0x{va:X} is not allocated (never, or already freed)"
            raise ValueError(msg)
        self.flush()  # a queued launch may use it: unmapped, its page would fault
        self._compute.free(self._allocations[va][0])
        del self._allocations[va]

    def write_va(self, va: int, data: ReadableBuffer) -> None:
        """Write ``data`` at ``va``: under a page through the memory window, else by the ring."""
        self._open()
        view = memoryview(data).cast("B")
        paddr = self._inside(va, len(view))
        if not view:
            return
        self.flush()  # a queued launch reads what it holds now, or writes it before this does
        if len(view) < WINDOW_BELOW:
            self._check_due()
            self._compute.poke(paddr, bytes(view))
        else:
            self._transfer.upload(va, view)  # checks the card before its first round

    def read_va(self, va: int, nbytes: int) -> bytes:
        out = bytearray(nbytes)
        self.read_va_into(va, out)
        return bytes(out)

    def read_va_into(self, va: int, buffer: WritableBuffer) -> int:
        """Fill ``buffer`` from ``va``; return how many bytes. It must be writable, contiguous."""
        self._open()
        view = memoryview(buffer)
        if view.readonly:
            msg = "read_va_into needs a writable buffer"
            raise TypeError(msg)
        view = view.cast("B")  # a buffer that is not contiguous raises TypeError here
        paddr = self._inside(va, len(view))
        if view:
            self.flush()  # what the queued launches write
        if len(view) >= WINDOW_BELOW:
            self._transfer.download(va, view)  # checks the card before its first round
        elif view:
            self._check()
            view[:] = self._compute.peek(paddr, len(view))
        return len(view)

    def _inside(self, va: int, nbytes: int) -> int:
        """Return the card address of ``[va, va + nbytes)``, which must lie in one allocation."""
        for start, (made, size) in self._allocations.items():
            if start <= va and va + nbytes <= start + size:
                return made.paddr + va - start
        msg = f"{nbytes} bytes at 0x{va:X} are not inside one allocation: nothing was sent"
        raise ValueError(msg)

    # -- kernels, completion, telemetry --------------------------------------------------------
    def enqueue(
        self,
        kernel: str | NvKernelSource,
        args: Sequence[int] | bytes,
        *,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
    ) -> None:
        """Queue ``kernel`` (compiled and loaded on first use) to run after every launch before it.

        A ``str`` names a packaged kernel; an ``NvKernelSource`` with ``source`` is the caller's.
        ``args`` are ints, one per declared kind, or for a kernel that declares none
        (``nv_kernels.amd_kernel``) its whole parameter block as bytes. A launch ``launch`` would
        refuse is refused before anything is queued or sent; with 64 queued, they are flushed
        first (``nv_queue.MOST``).
        """
        self._open()
        self._compute.refuse_launch(kernel, args, grid=grid, block=block)  # nothing sent yet
        if self._queue.full:
            self.flush()
        self._check_due()  # loading a kernel writes its image through the window
        with self._guarded():
            self._compute.load(kernel)
        self._queue.enqueue(kernel, args, grid=grid, block=block)

    def flush(self) -> None:
        """Run every queued launch, in order, as one chain; return once the last has finished.

        Nothing queued sends nothing, but a card that must be reset is refused all the same.
        The card is checked first when a second has passed since the last check: a flush
        stopped there sends nothing and keeps the launches queued; one that fails after it
        leaves every call refused until the card is reset (``NvQueue.flush``).
        """
        self.usable()
        if not self._queue:
            return
        self._check_due()
        with self._guarded():  # a flush's wait reads the dock: a read held there is what to hear
            self._queue.flush()

    def launch(
        self,
        kernel: str | NvKernelSource,
        args: Sequence[int] | bytes,
        *,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
    ) -> None:
        """``enqueue`` then ``flush``: return once ``kernel``, and all queued before it, ran."""
        self.enqueue(kernel, args, grid=grid, block=block)
        self.flush()

    def launch_bound(self, kernel: str | NvKernelSource) -> Block | None:
        """Compile ``kernel`` (or take it from the cache); return its launch bound. Sends nothing.

        AMD kernel text is written for exactly this block (``nv_launch.amd_geometry``).
        """
        self._open()
        return self._compute.launch_bound(kernel)

    def usable(self) -> None:
        """Raise, sending nothing, if the context is closed or the card must be reset."""
        self._open()
        self._compute.usable()

    def synchronize(self) -> None:
        """Flush (sending nothing if nothing is queued); raise if the card must be reset."""
        self.usable()
        self.flush()

    def read_telemetry(self) -> DeviceTelemetry:
        """Read the firmware's page (even at 80 C: it is how heat is seen); the dock as opened."""
        self._open()
        self._compute.usable()  # a card that must be reset may not answer the dock's read
        with self._guarded():
            readings = read_telemetry(self._card)
        return DeviceTelemetry(
            dock=self._dock,
            gpu=nv_gpu_telemetry(readings),
            vram_total_bytes=int(self._card.nvdev.vram_size),
            vram_allocated_bytes=sum(made.size for made, _ in self._allocations.values()),
            vram_cached_bytes=0,
        )

    def _check_due(self) -> None:
        """``_check``, when a second has passed since the last one that passed."""
        if time.monotonic() - self._checked_at >= CHECK_EVERY_S:
            self._check()

    def _check(self) -> None:
        """Stop work on a card off the bus, at 80 C or more, or whose readings stopped moving."""
        with self._guarded():
            self._compute.check()  # reads the whole dock for the readings
        self._checked_at = time.monotonic()

    @contextmanager
    def _guarded(self) -> Generator[None]:
        """Let an error through, unless it left a dock read held: then that is what to hear."""
        try:
            yield
        except Exception:
            self._open()
            raise

    def _open(self) -> None:
        if self._closed:
            msg = "the NVIDIA context is closed"
            raise NvContextError(msg)
        if (held := held_read(self._session)) is not None:
            msg = f"{held}. Close the context first: it sends nothing either"
            raise NvContextError(msg)

    # -- the end -------------------------------------------------------------------------------
    @property
    def closed(self) -> bool:
        """Say whether the context was closed (by its caller, or at interpreter exit)."""
        return self._closed

    def _close_at_exit(self) -> None:
        """Close a context this process opened and left open: its queue dropped, then reset."""
        if self._closed or self._owner_pid != os.getpid():
            return
        self.discard()
        self.close()

    def close(self) -> None:
        """Release the dock, reset the card, close the dock and hand the lock back; once.

        Queued launches are flushed first (not after a ``with`` body that raised: ``__exit__``
        drops them); if that fails the card is reset all the same and the failure raised. As
        the native close: with a dock read left armed nothing is sent, not even the reset;
        after a failed step the reset is still sent unless the dock no longer answers its own
        root bridge. Every failure is raised and leaves the lock marked (``let_go``).
        """
        if self._closed:
            return
        try:  # queued launches run first, so a failure among them is heard; the reset follows
            if self._queue and held_read(self._session) is None:
                self.flush()
        finally:
            self._closed = True
            with _live_lock:
                _live.discard(self)
            let_go(self._lock, _closing(self._session, self._endpoint), clean=True)


def _closing(session: UsbSession, endpoint: PciEndpoint) -> list[Callable[[], None]]:
    """Return the close's steps: put the card back as the native close does, close the dock."""

    def reset() -> None:
        if failures := put_card_back(session, endpoint, ()):
            raise put_back_error(failures)

    return [reset, session.close]


_live: "WeakSet[NvContext]" = WeakSet()  # every context opened and not yet closed
_live_lock = threading.RLock()


def _close_live_contexts() -> None:
    """At exit, close each context still open; a failure is a warning, the rest still go on.

    A Ctrl-C during one context's close does not stop the others: it is raised after them.
    """
    with _live_lock:
        contexts = tuple(_live)
    interrupted: BaseException | None = None
    for context in contexts:
        try:
            context._close_at_exit()  # noqa: SLF001
        except Exception as error:  # noqa: BLE001 - said, and the next context still closed
            warnings.warn(_exit_failure(context, error), RuntimeWarning, stacklevel=2)
        except BaseException as interruption:  # noqa: BLE001 - raised once every one was tried
            interrupted = interrupted or interruption
    if interrupted is not None:
        raise interrupted


def _exit_failure(context: NvContext, error: Exception) -> str:
    """Say what failed at exit and the next step: a power-cycle, or the card's reset."""
    said = f"{_CARD} could not be closed at exit: {error}"
    if held_read(context._session) is not None or isinstance(error, NvDockUnresponsiveError):  # noqa: SLF001
        return said  # its error already says to power-cycle the dock; nothing else helps
    return (
        f"{said}. The card may still be booted: the next open finds it booted, resets it and "
        "is refused, and the open after that boots it; or run `chestnut-smi`, which resets a "
        "card it finds booted"
    )


def _forget_inherited_contexts() -> None:
    """In a forked child: a fresh set and lock (the parent's lock may be held by a thread)."""
    global _live, _live_lock  # noqa: PLW0603
    _live = WeakSet()
    _live_lock = threading.RLock()


atexit.register(_close_live_contexts)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_inherited_contexts)

__all__ = ["WINDOW_BELOW", "NvContext", "NvContextError"]
