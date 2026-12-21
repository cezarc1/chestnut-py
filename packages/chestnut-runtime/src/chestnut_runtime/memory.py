from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum
from typing import NamedTuple


class MemorySpan(NamedTuple):
    """Contiguous virtual-address byte span ``(va, size)``."""

    va: int
    size: int

    @property
    def end(self) -> int:
        return self.va + self.size

    def overlaps(self, other: "MemorySpan") -> bool:
        return self.size > 0 and other.size > 0 and self.va < other.end and other.va < self.end


class BlockState(StrEnum):
    FREE = "free"
    ALLOCATED = "allocated"


@dataclass(frozen=True, slots=True)
class MemoryBlock:
    address: int
    size: int
    state: BlockState


class OutOfMemoryError(MemoryError):
    def __init__(self, size: int, alignment: int) -> None:
        self.size = size
        self.alignment = alignment
        super().__init__(f"Cannot allocate {size} bytes with alignment {alignment}")


class InvalidFreeError(ValueError):
    def __init__(self, address: int) -> None:
        self.address = address
        super().__init__(f"Address 0x{address:X} is not an allocated block start")


@dataclass(slots=True)
class _Block:
    size: int
    previous: int | None
    next: int | None
    state: BlockState


class TLSFAllocator:
    def __init__(self, size: int, base: int = 0, block_size: int = 16, lv2_cnt: int = 16) -> None:
        if size <= 0:
            msg = f"size must be positive, got {size}"
            raise ValueError(msg)
        if base < 0:
            msg = f"base must be non-negative, got {base}"
            raise ValueError(msg)
        if block_size <= 0:
            msg = f"block_size must be positive, got {block_size}"
            raise ValueError(msg)
        if lv2_cnt <= 0 or lv2_cnt & (lv2_cnt - 1):
            msg = f"lv2_cnt must be a positive power of two, got {lv2_cnt}"
            raise ValueError(msg)

        self._size = size
        self._base = base
        self._block_size = block_size
        self._second_level_bits = lv2_cnt.bit_length() - 1
        self._second_level_count = lv2_cnt
        self._free: list[dict[int, list[int]]] = [
            defaultdict(list) for _ in range(size.bit_length() + 1)
        ]
        self._level_counts = [0] * len(self._free)
        self._blocks = {
            0: _Block(size=size, previous=None, next=None, state=BlockState.FREE),
        }
        self._insert_free(0)

    @property
    def size(self) -> int:
        return self._size

    @property
    def base(self) -> int:
        return self._base

    @property
    def block_size(self) -> int:
        return self._block_size

    @property
    def blocks(self) -> tuple[MemoryBlock, ...]:
        return tuple(
            MemoryBlock(
                address=self._base + offset,
                size=self._blocks[offset].size,
                state=self._blocks[offset].state,
            )
            for offset in sorted(self._blocks)
        )

    def _levels(self, size: int) -> tuple[int, int]:
        first = size.bit_length()
        shift = max(0, first - 1 - self._second_level_bits)
        second = (size - (1 << (first - 1))) >> shift
        return first, second

    def _insert_free(self, start: int) -> None:
        block = self._blocks[start]
        first, second = self._levels(block.size)
        self._free[first][second].append(start)
        self._level_counts[first] += 1
        block.state = BlockState.FREE

    def _remove_free(self, start: int) -> None:
        block = self._blocks[start]
        first, second = self._levels(block.size)
        self._free[first][second].remove(start)
        self._level_counts[first] -= 1
        block.state = BlockState.ALLOCATED

    def _rounded_search_size(self, size: int) -> int:
        first = size.bit_length() - 1
        quantum = 1 << max(0, first - self._second_level_bits)
        return (size + quantum - 1) & -quantum

    def _find_free(self, size: int, align: int) -> int | None:
        first, second = self._levels(self._rounded_search_size(size))
        for candidate_first in range(first, len(self._free)):
            if self._level_counts[candidate_first] == 0:
                continue
            candidate_second = second if candidate_first == first else 0
            for bucket in range(candidate_second, self._second_level_count):
                for start in self._free[candidate_first][bucket]:
                    block = self._blocks[start]
                    aligned_start = (self._base + start + align - 1) & -align
                    if aligned_start + size <= self._base + start + block.size:
                        return start
        return None

    def _split(self, start: int, new_size: int) -> None:
        block = self._blocks[start]
        old_size = block.size
        old_next = block.next
        tail = start + new_size
        block.size = new_size
        block.next = tail
        self._blocks[tail] = _Block(
            size=old_size - new_size,
            previous=start,
            next=old_next,
            state=BlockState.ALLOCATED,
        )
        if old_next is not None:
            self._blocks[old_next].previous = tail

    def alloc(self, req_size: int, align: int = 1) -> int:
        if req_size <= 0:
            msg = f"req_size must be positive, got {req_size}"
            raise ValueError(msg)
        if align <= 0 or align & (align - 1):
            msg = f"align must be a positive power of two, got {align}"
            raise ValueError(msg)

        allocation_size = max(self._block_size, req_size)
        start = self._find_free(allocation_size, align)
        if start is None:
            raise OutOfMemoryError(allocation_size, align)

        self._remove_free(start)
        block_size = self._blocks[start].size
        aligned_start = (self._base + start + align - 1) & -align
        aligned_start -= self._base
        if aligned_start != start:
            head_size = aligned_start - start
            self._split(start, head_size)
            self._insert_free(start)
            start = aligned_start
            block_size -= head_size
        if block_size > allocation_size:
            self._split(start, allocation_size)
            self._insert_free(start + allocation_size)
        return self._base + start

    def free(self, start: int) -> None:
        offset = start - self._base
        block = self._blocks.get(offset) if 0 <= offset < self._size else None
        if block is None or block.state is not BlockState.ALLOCATED:
            raise InvalidFreeError(start)

        size = block.size
        next_offset = block.next
        previous_offset = block.previous
        if next_offset is not None and self._blocks[next_offset].state is BlockState.FREE:
            next_block = self._blocks[next_offset]
            self._remove_free(next_offset)
            size += next_block.size
            next_offset = next_block.next
            del self._blocks[offset + block.size]

        if previous_offset is not None and self._blocks[previous_offset].state is BlockState.FREE:
            previous_block = self._blocks[previous_offset]
            self._remove_free(previous_offset)
            del self._blocks[offset]
            offset = previous_offset
            size += previous_block.size

        merged = self._blocks[offset]
        merged.size = size
        merged.next = next_offset
        if next_offset is not None:
            self._blocks[next_offset].previous = offset
        self._insert_free(offset)
