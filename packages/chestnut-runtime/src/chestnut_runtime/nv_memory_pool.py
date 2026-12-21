"""Card memory for ``NvMemoryContext``: blocks by page size, kept when freed, unmapped on request.

Mapping a block on the card costs 16 ms at 32 KiB and about 99 ms at 1 MiB, and one nanoGPT step
allocates and frees 1,214 times over 28 sizes (design 2026-12-20, "Allocation"). So a freed block
is kept, by its size rounded up to the card's 4 KB page, for the next allocation of that size,
as ``MemoryContext`` keeps its own; only ``empty`` unmaps (about 64 ms a block on the card).
Spans are measured against the bytes asked for, not the page, as ``MemoryContext._access`` does.
The pool holds no lock and sends nothing but ``NvContext.allocate`` and ``free``: its caller
serializes and checks the card first.
"""

import bisect

from chestnut_runtime.memory_context import AllocationNotFoundError, MemoryAccessBoundsError
from chestnut_runtime.nv_context import NvContext
from chestnut_runtime.nv_dock_layout import PAGE


class NvMemoryPool:
    """Live blocks with the bytes asked for, and freed blocks by mapped size, on one card."""

    def __init__(self, card: NvContext) -> None:
        self._card = card
        self._live: dict[int, tuple[int, int]] = {}  # va: (bytes asked for, mapped size)
        self._bases: list[int] = []  # the live vas, sorted, to find the one a span is in
        self._pooled: dict[int, list[int]] = {}  # mapped size: freed blocks of that size
        self._reclaimed: set[int] = set()  # live when the card was let go

    def allocate(self, nbytes: int) -> int:
        """Return a block of ``nbytes``: a freed one of its page size, else a new mapping."""
        if not isinstance(nbytes, int) or isinstance(nbytes, bool):
            msg = f"nbytes must be an integer, got {type(nbytes).__name__}"
            raise TypeError(msg)
        if nbytes < 0:
            msg = f"nbytes must be nonnegative, got {nbytes}"
            raise ValueError(msg)
        if nbytes == 0:
            msg = "nbytes must be positive for allocation"
            raise ValueError(msg)
        size = -(-nbytes // PAGE) * PAGE
        pooled = self._pooled.get(size, [])
        va = pooled.pop() if pooled else self._card.allocate(size)
        self._live[va] = nbytes, size
        bisect.insort(self._bases, va)
        return va

    def free(self, va: int) -> None:
        """Keep the block at ``va`` for reuse; an address not live raises, as MemoryContext's."""
        if va not in self._live:
            raise AllocationNotFoundError(va)
        _nbytes, size = self._live.pop(va)
        del self._bases[bisect.bisect_left(self._bases, va)]
        # Still mapped: launches queued on it run, in call order, before its next owner's.
        self._pooled.setdefault(size, []).append(va)

    def empty(self) -> None:
        """Unmap every freed block; one leaves the pool only once its unmap is done."""
        for blocks in self._pooled.values():
            while blocks:
                self._card.free(blocks[-1])
                blocks.pop()

    def access(self, va: int, nbytes: int) -> None:
        """Refuse a span not inside one live allocation's bytes asked for (``MemoryContext``)."""
        at = bisect.bisect_right(self._bases, va) - 1
        if at < 0:
            raise AllocationNotFoundError(va)
        base = self._bases[at]
        asked, offset = self._live[base][0], va - base
        if not (offset < asked or (nbytes == 0 and offset == asked)):
            raise AllocationNotFoundError(va)
        if nbytes > asked - offset:
            raise MemoryAccessBoundsError(va, nbytes, asked - offset)

    def let_go(self) -> None:
        """Forget every block: the card's reset takes its mappings. Live ones are remembered."""
        self._reclaimed.update(self._live)
        self._live.clear()
        self._bases.clear()
        self._pooled.clear()

    def reclaimed(self, va: int) -> bool:
        """Say whether ``va`` was live when the card was let go; forget it (true once)."""
        if va not in self._reclaimed:
            return False
        self._reclaimed.discard(va)
        return True


__all__ = ["NvMemoryPool"]
