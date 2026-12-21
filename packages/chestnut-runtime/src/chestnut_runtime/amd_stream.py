from dataclasses import dataclass
from typing import NamedTuple

AMD_STREAM_KERNARG_SLOT_SIZE = 256
AMD_STREAM_KERNARG_SLOT_COUNT = 4096
_SLOT_ALIGNMENT = 64


class StreamSlot(NamedTuple):
    """Reserved stream-buffer slot as ``(virtual, physical)`` addresses."""

    virtual: int
    physical: int


@dataclass(frozen=True, slots=True)
class _ArenaEntry:
    start: int
    end: int
    timeline_value: int


class KernargRing:
    def __init__(
        self, base_virtual: int, base_physical: int, slot_count: int, slot_size: int
    ) -> None:
        if slot_count <= 0:
            msg = f"slot_count must be positive, got {slot_count}"
            raise ValueError(msg)
        if slot_size <= 0 or slot_size % _SLOT_ALIGNMENT:
            msg = f"slot_size must be a positive multiple of {_SLOT_ALIGNMENT}, got {slot_size}"
            raise ValueError(msg)
        self.base_virtual = base_virtual
        self.base_physical = base_physical
        self.slot_count = slot_count
        self.slot_size = slot_size
        self._values: list[int | None] = [None] * slot_count
        self._next = 0
        self._last_value = 0

    def blocking_value(self) -> int | None:
        return self._values[self._next]

    def reserve(self, timeline_value: int) -> StreamSlot:
        if timeline_value <= self._last_value:
            msg = f"timeline values must increase, got {timeline_value} after {self._last_value}"
            raise ValueError(msg)
        slot = self._next
        self._values[slot] = timeline_value
        self._last_value = timeline_value
        self._next = (slot + 1) % self.slot_count
        offset = slot * self.slot_size
        return StreamSlot(self.base_virtual + offset, self.base_physical + offset)

    def reset(self) -> None:
        self._values = [None] * self.slot_count
        self._next = 0


AMD_STREAM_ARENA_SIZE = 1 << 20


class CommandArena:
    def __init__(self, base_virtual: int, base_physical: int, size: int) -> None:
        if size <= 0 or size % _SLOT_ALIGNMENT:
            msg = f"size must be a positive multiple of {_SLOT_ALIGNMENT}, got {size}"
            raise ValueError(msg)
        self.base_virtual = base_virtual
        self.base_physical = base_physical
        self.size = size
        self._next = 0
        self._live: list[_ArenaEntry] = []

    def _start(self, nbytes: int) -> int:
        if nbytes > self.size:
            msg = f"command buffer of {nbytes} bytes exceeds the {self.size}-byte arena"
            raise ValueError(msg)
        return 0 if self._next + nbytes > self.size else self._next

    def _overlapping(self, start: int, nbytes: int) -> list[_ArenaEntry]:
        end = start + nbytes
        return [entry for entry in self._live if entry.start < end and start < entry.end]

    def blocking_value(self, nbytes: int) -> int | None:
        overlapped = self._overlapping(self._start(nbytes), nbytes)
        return max((entry.timeline_value for entry in overlapped), default=None)

    def reserve(self, nbytes: int, timeline_value: int) -> StreamSlot:
        start = self._start(nbytes)
        overlapped = self._overlapping(start, nbytes)
        self._live = [entry for entry in self._live if entry not in overlapped]
        self._live.append(_ArenaEntry(start, start + nbytes, timeline_value))
        self._next = start + nbytes
        return StreamSlot(self.base_virtual + start, self.base_physical + start)

    def reset(self) -> None:
        self._live.clear()
        self._next = 0
