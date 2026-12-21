import random

import pytest

from chestnut_runtime import (
    BlockState,
    InvalidFreeError,
    MemoryBlock,
    MemorySpan,
    OutOfMemoryError,
    TLSFAllocator,
)


def _block(address: int, size: int, state: BlockState) -> MemoryBlock:
    return MemoryBlock(address=address, size=size, state=state)


def _can_allocate(allocator: TLSFAllocator, size: int, alignment: int) -> bool:
    allocation_size = max(size, allocator.block_size)
    return any(
        block.state is BlockState.FREE
        and ((block.address + alignment - 1) & -alignment) + allocation_size
        <= block.address + block.size
        for block in allocator.blocks
    )


def _check_model(allocator: TLSFAllocator, allocations: dict[int, int]) -> None:
    address = allocator.base
    actual_allocations: dict[int, int] = {}
    previous_state: BlockState | None = None
    for block in allocator.blocks:
        assert block.address == address
        assert block.size > 0
        assert not (previous_state is BlockState.FREE and block.state is BlockState.FREE)
        if block.state is BlockState.ALLOCATED:
            actual_allocations[block.address] = block.size
        address += block.size
        previous_state = block.state
    assert address == allocator.base + allocator.size
    assert actual_allocations == allocations


def test_exact_size_allocation_consumes_the_entire_range() -> None:
    allocator = TLSFAllocator(64, base=0x2000, block_size=16)

    assert allocator.alloc(64) == 0x2000
    assert allocator.blocks == (_block(0x2000, 64, BlockState.ALLOCATED),)
    with pytest.raises(OutOfMemoryError):
        allocator.alloc(1)

    allocator.free(0x2000)
    assert allocator.blocks == (_block(0x2000, 64, BlockState.FREE),)


def test_allocation_splits_the_free_block_and_preserves_the_base() -> None:
    allocator = TLSFAllocator(128, base=0x1000_0000, block_size=16)

    address = allocator.alloc(32)

    assert address == 0x1000_0000
    assert allocator.size == 128
    assert allocator.base == 0x1000_0000
    assert allocator.block_size == 16
    assert allocator.blocks == (
        _block(0x1000_0000, 32, BlockState.ALLOCATED),
        _block(0x1000_0020, 96, BlockState.FREE),
    )


def test_small_allocations_use_the_minimum_block_size() -> None:
    allocator = TLSFAllocator(64, block_size=16)

    assert allocator.alloc(1) == 0
    assert allocator.blocks == (
        _block(0, 16, BlockState.ALLOCATED),
        _block(16, 48, BlockState.FREE),
    )


def test_alignment_splits_the_head_and_applies_to_absolute_addresses() -> None:
    allocator = TLSFAllocator(256, base=0x1003, block_size=16)

    address = allocator.alloc(16, align=64)

    assert address == 0x1040
    assert address % 64 == 0
    assert allocator.blocks == (
        _block(0x1003, 61, BlockState.FREE),
        _block(0x1040, 16, BlockState.ALLOCATED),
        _block(0x1050, 179, BlockState.FREE),
    )
    allocator.free(address)
    assert allocator.blocks == (_block(0x1003, 256, BlockState.FREE),)


def test_free_coalesces_both_neighbors_at_once() -> None:
    allocator = TLSFAllocator(96, block_size=16)
    addresses = [allocator.alloc(32) for _ in range(3)]
    allocator.free(addresses[0])
    allocator.free(addresses[2])

    allocator.free(addresses[1])

    assert allocator.blocks == (_block(0, 96, BlockState.FREE),)


def test_freed_space_is_reused_and_split_again() -> None:
    allocator = TLSFAllocator(96, block_size=16)
    addresses = [allocator.alloc(32) for _ in range(3)]
    allocator.free(addresses[1])

    reused = allocator.alloc(24)

    assert reused == addresses[1]
    assert allocator.blocks[1:3] == (
        _block(reused, 24, BlockState.ALLOCATED),
        _block(reused + 24, 8, BlockState.FREE),
    )


def test_fragmentation_rejects_large_requests_despite_enough_total_free_space() -> None:
    allocator = TLSFAllocator(128, block_size=16)
    addresses = [allocator.alloc(32) for _ in range(4)]
    allocator.free(addresses[0])
    allocator.free(addresses[2])

    with pytest.raises(OutOfMemoryError):
        allocator.alloc(64)

    assert allocator.alloc(32) == addresses[0]


def test_invalid_interior_and_out_of_range_frees_are_rejected() -> None:
    allocator = TLSFAllocator(128, base=0x4000, block_size=16)
    address = allocator.alloc(16)

    for invalid_address in (address - 1, address + 1, allocator.base + allocator.size):
        with pytest.raises(InvalidFreeError) as caught:
            allocator.free(invalid_address)
        assert caught.value.address == invalid_address

    allocator.free(address)
    with pytest.raises(InvalidFreeError):
        allocator.free(allocator.base + 16)


def test_double_free_does_not_corrupt_the_free_list() -> None:
    allocator = TLSFAllocator(64, block_size=16)
    address = allocator.alloc(16)
    allocator.free(address)
    before = allocator.blocks

    with pytest.raises(InvalidFreeError):
        allocator.free(address)

    assert allocator.blocks == before
    assert allocator.alloc(64) == 0


@pytest.mark.parametrize("size", [0, -1])
def test_zero_and_negative_allocation_sizes_are_rejected(size: int) -> None:
    allocator = TLSFAllocator(64)
    with pytest.raises(ValueError, match="req_size must be positive"):
        allocator.alloc(size)


@pytest.mark.parametrize("alignment", [0, 3])
def test_invalid_alignments_are_rejected(alignment: int) -> None:
    allocator = TLSFAllocator(64)
    with pytest.raises(ValueError, match="align must be a positive power of two"):
        allocator.alloc(1, align=alignment)


def test_full_exhaustion_reports_a_typed_memory_error() -> None:
    allocator = TLSFAllocator(64, block_size=16)
    addresses = [allocator.alloc(16) for _ in range(4)]
    before = allocator.blocks

    with pytest.raises(OutOfMemoryError) as caught:
        allocator.alloc(16)

    assert caught.value.size == 16
    assert caught.value.alignment == 1
    assert allocator.blocks == before
    for address in addresses:
        allocator.free(address)
    assert allocator.blocks == (_block(0, 64, BlockState.FREE),)


def test_randomized_operations_match_a_simple_interval_model() -> None:
    allocator = TLSFAllocator(1024, base=0x1003, block_size=16)
    rng = random.Random(0xC0FFEE)  # noqa: S311
    allocations: dict[int, int] = {}
    sizes = (1, 7, 16, 17, 31, 32, 33, 64, 80, 128, 256)
    alignments = (1, 2, 4, 8, 16, 32, 64)

    for _ in range(2000):
        if allocations and rng.random() < 0.45:
            address = rng.choice(tuple(allocations))
            allocator.free(address)
            del allocations[address]
        else:
            size = rng.choice(sizes)
            alignment = rng.choice(alignments)
            if _can_allocate(allocator, size, alignment):
                address = allocator.alloc(size, align=alignment)
                assert address % alignment == 0
                allocations[address] = max(size, allocator.block_size)
            else:
                with pytest.raises(OutOfMemoryError):
                    allocator.alloc(size, align=alignment)
        _check_model(allocator, allocations)

    addresses = list(allocations)
    rng.shuffle(addresses)
    for address in addresses:
        allocator.free(address)
    assert allocator.blocks == (_block(allocator.base, allocator.size, BlockState.FREE),)


def test_memory_span_end_overlaps_and_tuple_compatibility() -> None:
    span = MemorySpan(0x1000, 0x200)
    assert span == (0x1000, 0x200)
    assert (span.va, span.size, span.end) == (0x1000, 0x200, 0x1200)

    # Adjacent ranges do not overlap; partial and exact overlaps do.
    assert not span.overlaps(MemorySpan(0x1200, 0x100))
    assert not span.overlaps(MemorySpan(0x0E00, 0x200))
    assert span.overlaps(MemorySpan(0x11FF, 1))
    assert span.overlaps(MemorySpan(0x1000, 0x200))
    assert span.overlaps(MemorySpan(0x0F00, 0x400))

    # Zero-sized spans never overlap anything, even inside another span's bounds.
    assert not span.overlaps(MemorySpan(0x1100, 0))
    assert not MemorySpan(0x1100, 0).overlaps(span)
