import pytest

from chestnut_runtime.amd_stream import CommandArena, KernargRing, StreamSlot

_VIRTUAL = 0x7100_0020_0000
_PHYSICAL = 0x0040_0000
_SLOT = 1024


def test_kernarg_ring_reuses_slot_only_after_its_value_completes() -> None:
    ring = KernargRing(_VIRTUAL, _PHYSICAL, slot_count=2, slot_size=_SLOT)

    assert ring.blocking_value() is None
    assert ring.reserve(1) == (_VIRTUAL, _PHYSICAL)
    assert ring.blocking_value() is None
    assert ring.reserve(2) == (_VIRTUAL + _SLOT, _PHYSICAL + _SLOT)
    assert ring.blocking_value() == 1
    assert ring.reserve(3) == (_VIRTUAL, _PHYSICAL)
    assert ring.blocking_value() == 2


def test_kernarg_ring_reset_frees_every_slot() -> None:
    ring = KernargRing(_VIRTUAL, _PHYSICAL, slot_count=2, slot_size=_SLOT)
    ring.reserve(1)
    ring.reserve(2)
    ring.reset()
    assert ring.blocking_value() is None
    assert ring.reserve(3) == (_VIRTUAL, _PHYSICAL)


def test_kernarg_ring_rejects_bad_geometry_and_values() -> None:
    with pytest.raises(ValueError, match="slot_count"):
        KernargRing(_VIRTUAL, _PHYSICAL, slot_count=0, slot_size=_SLOT)
    with pytest.raises(ValueError, match="slot_size"):
        KernargRing(_VIRTUAL, _PHYSICAL, slot_count=2, slot_size=100)
    ring = KernargRing(_VIRTUAL, _PHYSICAL, slot_count=2, slot_size=_SLOT)
    ring.reserve(5)
    with pytest.raises(ValueError, match="increase"):
        ring.reserve(5)


def test_command_arena_wraps_and_blocks_on_overlapped_batches() -> None:
    arena = CommandArena(_VIRTUAL, 0, size=4096)
    assert arena.blocking_value(1024) is None
    assert arena.reserve(1024, 1) == (_VIRTUAL, 0)
    assert arena.reserve(2048, 2) == (_VIRTUAL + 1024, 1024)
    assert arena.blocking_value(1024) is None
    assert arena.reserve(1024, 3) == (_VIRTUAL + 3072, 3072)
    # The arena is full; the next reservation wraps and overlaps batch 1 (and 2 if larger).
    assert arena.blocking_value(1024) == 1
    assert arena.blocking_value(2048) == 2
    assert arena.reserve(2048, 4) == (_VIRTUAL, 0)
    assert arena.blocking_value(1024) is None
    assert arena.blocking_value(2048) == 3
    with pytest.raises(ValueError, match="exceeds"):
        arena.reserve(8192, 5)


def test_stream_slot_exposes_named_addresses_and_tuple_equality() -> None:
    ring = KernargRing(_VIRTUAL, _PHYSICAL, slot_count=2, slot_size=_SLOT)
    ring_slot = ring.reserve(1)
    assert isinstance(ring_slot, StreamSlot)
    assert (ring_slot.virtual, ring_slot.physical) == (_VIRTUAL, _PHYSICAL)
    assert ring_slot == (_VIRTUAL, _PHYSICAL)

    arena = CommandArena(_VIRTUAL, _PHYSICAL, size=4096)
    arena_slot = arena.reserve(1024, 1)
    assert isinstance(arena_slot, StreamSlot)
    assert (arena_slot.virtual, arena_slot.physical) == (_VIRTUAL, _PHYSICAL)
