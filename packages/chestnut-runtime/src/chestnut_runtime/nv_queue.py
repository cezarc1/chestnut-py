"""Launches queued on the host, then sent as one chain: one doorbell, one wait for the last.

Every launch through the dock costs USB round trips: alone, its writes, the doorbell and its
wait took 1.7 ms on the card, and a nanoGPT step makes about 1,474. So launches queue here, as
TinyGrad's NV queue chains them at 737eab8 (``NVComputeRenderer.select``, ops_nv.py:165-187),
and a flush sends up to 64 as one chain. The queue probe on the card (2026-12-20) proved this way
and no other: 0 wrong words of 262,144 for chains of 2, 8 and 64 and 20 flushes of 64 back to
back, 0.069 ms a launch in flushes of 64 against 1.70 ms alone.

``enqueue`` builds a launch on the host (``NvLauncher.pack``: its launch block and its own
constants buffer 0) and sends nothing. ``flush``, with every earlier flush already waited for:

1. one 16-byte write zeroes the semaphore the last launch releases (``NvCompute.semaphore``);
2. one write puts every launch block and constants buffer in a region of card memory, adjacent,
   each launch block naming the next as its dependent (``chained``): through the
   memory window below ``RING_FROM`` bytes, else by one round of the transfer ring
   (``NvTransfer.upload_checked``: the card was checked within the second by ``NvContext``);
3. one write of the pushbuffer (local memory, the caches invalidated, one ``SEND_PCAS`` for the
   first block) and one of its ring entry, then GPPut and the doorbell (``NvCompute.submit``);
4. one wait, from the doorbell on, for the last launch block's own completion value, up to the
   launcher's timeout for the whole flush.

A flush of one is 6 dock writes and one wait; the launch it replaced was 8 writes and two
waits (it had a constants buffer, two semaphores and a host engine release of its own).

The region is session scratch from the low allocator (``NvCompute.alloc``, below 2**40, as
launch block pointers are stored ``>> 8`` in 32 bits: a region past that is refused); it grows
when a flush needs more and is reused by every flush, which is safe because each flush is waited
for before the next is written. Not proven on the card, so not done: more than 64 launches in a
chain, two flushes in flight. Which launch of a failed flush failed is not known (one value is
waited for): a flush that fails once anything may have been sent, the region's mapping
included, leaves the session refusing every call until the card is reset, as one launch did,
and drops its launches. ``discard`` drops them sending nothing (a ``with`` body that raised).
"""

import itertools
from collections.abc import Sequence
from typing import Final

from chestnut_runtime.nv_compute import NvAlloc, NvLaunchError
from chestnut_runtime.nv_dock_layout import PAGE
from chestnut_runtime.nv_kernels import NvKernelSource
from chestnut_runtime.nv_launch import LAUNCH_VALUE, NvLauncher, NvPacked, write_address
from chestnut_runtime.nv_tinygrad import load
from chestnut_runtime.nv_transfer import NvTransfer

_program = load("tinygrad.runtime.support.nv.program")

MOST: Final = 64  # launches in one chain: the most the card ran (queue probe, 2026-12-20)
# The probe's region writes on the card: through the window 0.6 ms for 1.5 KB, 1.85 ms for 6 KB
# and 13.5 ms for 48 KB (about 0.28 ms a KB); one ring round 2.5 to 2.8 ms whatever the size,
# of which about 1 ms was the transfer's own health check (a 512 KB dock read and the boot
# register's), which ``upload_checked`` leaves out. The two meet near 5 KB.
RING_FROM: Final = 0x1400
_POINTER_LIMIT: Final = 1 << 40  # SEND_PCAS_A and dependent_qmd0_pointer hold an address >> 8


def chained(launches: Sequence[NvPacked], at: int, done: int, value: int) -> bytes:
    """Lay ``launches`` out from card virtual address ``at`` as one chain; return the bytes.

    Each launch is its launch block, then its own constants buffer 0. Every block but the last
    names the next as its dependent, to be scheduled once it has finished, as TinyGrad's
    ``NVComputeRenderer.select`` chains them (ops_nv.py:175-180 at 737eab8: action 1, the
    SCHEDULE of ``NVC6C0_QMDV03_00_DEPENDENT_QMD0_ACTION``, and prefetch); only the last releases
    ``value`` at ``done``.
    """
    starts = list(itertools.accumulate((launch.slot_bytes for launch in launches), initial=at))
    out = bytearray(starts[-1] - at)
    for i, launch in enumerate(launches):
        qmd = _program.QMD("NV", bytearray(launch.launch_block))
        write_address(qmd, "constant_buffer_addr", starts[i] + launch.constants_at, "_0")
        if i + 1 < len(launches):
            link = {"pointer": starts[i + 1] >> 8, "action": 1, "prefetch": 1, "enable": 1}
            qmd.write(**{f"dependent_qmd0_{field}": v for field, v in link.items()})
        else:
            write_address(qmd, "release0_address", done)
            write_address(qmd, "release0_payload", value)
            qmd.write(release0_enable=1, release0_structure_size=2, release0_payload64b=1)
        block, constants = starts[i] - at, starts[i] - at + launch.constants_at
        out[block : block + len(qmd.mv)] = bytes(qmd.mv)
        out[constants : constants + len(launch.constants)] = launch.constants
    return bytes(out)


class NvQueue:
    """Launches built on the host, waiting for ``flush``; not thread-safe (``NvContext``'s)."""

    def __init__(self, launcher: NvLauncher, transfer: NvTransfer) -> None:
        self._launcher, self._transfer = launcher, transfer
        self._pending: list[NvPacked] = []
        self._region: NvAlloc | None = None

    def __len__(self) -> int:
        return len(self._pending)

    def discard(self) -> None:
        """Drop every queued launch, sending nothing (a ``with`` body raised: see NvContext)."""
        self._pending = []

    @property
    def full(self) -> bool:
        """Whether another launch would make the chain longer than ``MOST``."""
        return len(self._pending) >= MOST

    def enqueue(
        self,
        kernel: str | NvKernelSource,
        args: Sequence[int] | bytes,
        *,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
    ) -> None:
        """Queue a launch of a loaded ``kernel``; refused (``NvLauncher.pack``) queues nothing."""
        if self.full:
            msg = f"{MOST} launches are queued, the longest chain run on the card: flush first"
            raise NvLaunchError(msg)
        self._pending.append(self._launcher.pack(kernel, args, grid=grid, block=block))

    def flush(self) -> None:
        """Send every queued launch as one chain; return once the last one's value is there."""
        launches, launcher = self._pending, self._launcher
        if not launches:
            return
        names = f"{launches[0].name} to {launches[-1].name}"
        count = f"{len(launches)} launch{'es' if len(launches) > 1 else ''}"
        what = f"a flush of {count} ({names}): the last's release"
        try:  # from the region's mapping on, anything may have been sent
            launcher.usable()
            region = self._room(sum(launch.slot_bytes for launch in launches) + PAGE)
            done = launcher.semaphore()
            value = LAUNCH_VALUE | (launcher.compute_channel.put & 0xFFFF)
            image = chained(launches, region.va, done, value)
            if len(image) < RING_FROM:
                launcher.poke(region.paddr, image)
            else:
                self._transfer.upload_checked(region.va, image)
            local = max(launch.local_bytes for launch in launches)
            launcher.submit(launcher.compute_channel, launcher.program(region.va, local))
            launcher.wait(done, value, what, launcher.timeout_s)
        except BaseException:
            launcher.refuse_until_reset(f"{what} was not seen; which launches ran is not known")
            raise
        finally:
            self._pending = []

    def _room(self, size: int) -> NvAlloc:
        """Return the region, ``size`` bytes or more; every flush that used it was waited for.

        ``size`` has a page past the last constants buffer: what the card prefetches beyond it
        is mapped (TinyGrad pads its program images the same way).
        """
        if self._region is None or self._region.size < size:
            old, self._region = self._region, None  # never freed twice, however this ends
            if old is not None:
                self._launcher.free(old)
            self._region = self._launcher.alloc(size)
        region = self._region
        if region.va + region.size > _POINTER_LIMIT:  # QMD.write would not mask a wider value
            msg = (
                f"the launch-block region at 0x{region.va:X} passes 2**40: launch-block pointers "
                "are stored >> 8 in 32 bits"
            )
            raise NvLaunchError(msg)
        return region


__all__ = ["MOST", "RING_FROM", "NvQueue", "chained"]
