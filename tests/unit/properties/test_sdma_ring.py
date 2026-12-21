import struct
import unittest
from collections import deque

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    invariant,
    precondition,
    rule,
    run_state_machine_as_test,
)

from chestnut_runtime.amd_sdma import (
    AmdSdmaStateError,
    SdmaRingWrite,
    SdmaSubmission,
    plan_sdma_ring_submission,
)

_RING_EXPONENTS = st.integers(min_value=8, max_value=16)
_UNINITIALIZED_BYTE = 0xA5


def _decode_ring_stream(
    ring_mem: bytearray,
    *,
    ring_bytes: int,
    rptr_bytes: int,
    target_rptr_bytes: int,
    expected_packets: deque[tuple[int, ...]],
) -> int:
    cursor = rptr_bytes
    while cursor < target_rptr_bytes:
        ring_off = cursor % ring_bytes
        (header,) = struct.unpack_from("<I", ring_mem, ring_off)
        if header == 0:
            cursor += 4
            continue
        assert expected_packets, f"Decoded unexpected non-NOP header 0x{header:08X} at {cursor}"
        expected = expected_packets[0]
        pkt_bytes = len(expected) * 4
        assert cursor + pkt_bytes <= target_rptr_bytes
        # Every real SDMA packet must reside contiguously without splitting across ring_bytes.
        assert ring_off + pkt_bytes <= ring_bytes
        actual = struct.unpack_from(f"<{len(expected)}I", ring_mem, ring_off)
        assert actual == expected
        expected_packets.popleft()
        cursor += pkt_bytes
    return cursor


def _verify_and_apply_submission(  # noqa: PLR0913
    ring_mem: bytearray,
    submission: SdmaSubmission,
    *,
    ring_bytes: int,
    wptr_bytes: int,
    rptr_bytes: int,
    ring_off: int,
    pad_bytes: int,
    cmd_bytes: int,
) -> None:
    expected_new_wptr = wptr_bytes + pad_bytes + cmd_bytes
    assert isinstance(submission, SdmaSubmission)
    assert submission.new_wptr_bytes == expected_new_wptr
    assert submission.new_wptr_bytes > wptr_bytes
    assert (submission.new_wptr_bytes - rptr_bytes) <= ring_bytes

    if pad_bytes > 0:
        assert len(submission.writes) == 2
        pad_write, cmd_write = submission.writes
        assert isinstance(pad_write, SdmaRingWrite)
        assert pad_write.ring_offset_bytes == ring_off
        assert pad_write.ring_offset_bytes + len(pad_write.payload) == ring_bytes
        assert pad_write.payload == b"\x00" * pad_bytes
        assert cmd_write.ring_offset_bytes == 0
        assert len(cmd_write.payload) == cmd_bytes
    else:
        assert len(submission.writes) == 1
        (cmd_write,) = submission.writes
        assert cmd_write.ring_offset_bytes == ring_off
        assert len(cmd_write.payload) == cmd_bytes

    for write in submission.writes:
        assert 0 <= write.ring_offset_bytes < ring_bytes
        assert write.ring_offset_bytes % 4 == 0
        assert len(write.payload) > 0
        assert len(write.payload) % 4 == 0
        assert write.ring_offset_bytes + len(write.payload) <= ring_bytes
        ring_mem[write.ring_offset_bytes : write.ring_offset_bytes + len(write.payload)] = (
            write.payload
        )


@given(
    ring_exp=_RING_EXPONENTS,
    ops=st.lists(
        st.tuples(
            st.booleans(),
            st.integers(min_value=1, max_value=256),
            st.integers(min_value=0, max_value=100),
        ),
        min_size=1,
        max_size=45,
    ),
)
def test_plan_sdma_ring_submission_preserves_unconsumed_bytes_and_reconstructs_packets(
    ring_exp: int,
    ops: list[tuple[bool, int, int]],
) -> None:
    ring_bytes = 1 << ring_exp
    max_packet_dwords = ring_bytes // 8
    ring_mem = bytearray([_UNINITIALIZED_BYTE]) * ring_bytes
    wptr_bytes = 0
    rptr_bytes = 0
    expected_packets: deque[tuple[int, ...]] = deque()
    packet_boundaries: deque[int] = deque()
    serial = 1

    for do_consume, raw_dwords, consume_pct in ops:
        if do_consume and packet_boundaries:
            steps_to_retire = max(1, (len(packet_boundaries) * consume_pct) // 100)
            target_rptr = rptr_bytes
            for _ in range(min(steps_to_retire, len(packet_boundaries))):
                target_rptr = packet_boundaries.popleft()
            rptr_bytes = _decode_ring_stream(
                ring_mem,
                ring_bytes=ring_bytes,
                rptr_bytes=rptr_bytes,
                target_rptr_bytes=target_rptr,
                expected_packets=expected_packets,
            )

        dword_count = 1 + ((raw_dwords - 1) % max_packet_dwords)
        packet = tuple(((serial + idx) & 0x7FFF_FFFF) | 0x8000_0000 for idx in range(dword_count))
        serial += dword_count

        cmd_bytes = dword_count * 4
        ring_off = wptr_bytes % ring_bytes
        pad_bytes = (ring_bytes - ring_off) if (ring_off + cmd_bytes > ring_bytes) else 0
        expected_new_wptr = wptr_bytes + pad_bytes + cmd_bytes

        if expected_new_wptr - rptr_bytes > ring_bytes:
            with pytest.raises(AmdSdmaStateError):
                plan_sdma_ring_submission(
                    packet,
                    ring_bytes=ring_bytes,
                    wptr_bytes=wptr_bytes,
                    rptr_bytes=rptr_bytes,
                )
            continue

        unconsumed_positions = [pos % ring_bytes for pos in range(rptr_bytes, wptr_bytes)]
        unconsumed_before = bytes(ring_mem[idx] for idx in unconsumed_positions)

        submission = plan_sdma_ring_submission(
            packet,
            ring_bytes=ring_bytes,
            wptr_bytes=wptr_bytes,
            rptr_bytes=rptr_bytes,
        )
        _verify_and_apply_submission(
            ring_mem,
            submission,
            ring_bytes=ring_bytes,
            wptr_bytes=wptr_bytes,
            rptr_bytes=rptr_bytes,
            ring_off=ring_off,
            pad_bytes=pad_bytes,
            cmd_bytes=cmd_bytes,
        )

        unconsumed_after = bytes(ring_mem[idx] for idx in unconsumed_positions)
        assert unconsumed_after == unconsumed_before

        wptr_bytes = submission.new_wptr_bytes
        expected_packets.append(packet)
        packet_boundaries.append(wptr_bytes)

    rptr_bytes = _decode_ring_stream(
        ring_mem,
        ring_bytes=ring_bytes,
        rptr_bytes=rptr_bytes,
        target_rptr_bytes=wptr_bytes,
        expected_packets=expected_packets,
    )
    assert rptr_bytes == wptr_bytes
    assert not expected_packets


class SdmaRingStateMachine(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.ring_bytes = 1024
        self.ring_mem = bytearray([_UNINITIALIZED_BYTE]) * self.ring_bytes
        self.wptr_bytes = 0
        self.rptr_bytes = 0
        self.expected_packets: deque[tuple[int, ...]] = deque()
        self.boundaries: deque[int] = deque()
        self._serial = 1

    @rule(dword_count=st.integers(min_value=1, max_value=128))
    def submit(self, dword_count: int) -> None:
        packet = tuple((self._serial + idx) | 1 for idx in range(dword_count))
        self._serial = (self._serial + dword_count) & 0x3FFF_FFFF

        cmd_bytes = dword_count * 4
        ring_off = self.wptr_bytes % self.ring_bytes
        pad_bytes = (self.ring_bytes - ring_off) if (ring_off + cmd_bytes > self.ring_bytes) else 0
        needed = pad_bytes + cmd_bytes

        if (self.wptr_bytes + needed - self.rptr_bytes) > self.ring_bytes:
            with pytest.raises(AmdSdmaStateError):
                plan_sdma_ring_submission(
                    packet,
                    ring_bytes=self.ring_bytes,
                    wptr_bytes=self.wptr_bytes,
                    rptr_bytes=self.rptr_bytes,
                )
            return

        unconsumed_positions = [
            pos % self.ring_bytes for pos in range(self.rptr_bytes, self.wptr_bytes)
        ]
        before = bytes(self.ring_mem[idx] for idx in unconsumed_positions)

        sub = plan_sdma_ring_submission(
            packet,
            ring_bytes=self.ring_bytes,
            wptr_bytes=self.wptr_bytes,
            rptr_bytes=self.rptr_bytes,
        )
        for write in sub.writes:
            end = write.ring_offset_bytes + len(write.payload)
            self.ring_mem[write.ring_offset_bytes : end] = write.payload

        after = bytes(self.ring_mem[idx] for idx in unconsumed_positions)
        assert after == before

        self.wptr_bytes = sub.new_wptr_bytes
        self.expected_packets.append(packet)
        self.boundaries.append(self.wptr_bytes)

    @precondition(lambda self: bool(self.boundaries))
    @rule(count=st.integers(min_value=1, max_value=8))
    def consume(self, count: int) -> None:
        target = self.rptr_bytes
        for _ in range(min(count, len(self.boundaries))):
            target = self.boundaries.popleft()
        self.rptr_bytes = _decode_ring_stream(
            self.ring_mem,
            ring_bytes=self.ring_bytes,
            rptr_bytes=self.rptr_bytes,
            target_rptr_bytes=target,
            expected_packets=self.expected_packets,
        )

    @invariant()
    def pointers_stay_monotonic_and_bounded(self) -> None:
        assert 0 <= self.rptr_bytes <= self.wptr_bytes
        assert self.rptr_bytes % 4 == 0
        assert self.wptr_bytes % 4 == 0
        assert (self.wptr_bytes - self.rptr_bytes) <= self.ring_bytes
        assert len(self.expected_packets) == len(self.boundaries)


class TestSdmaRingStateMachine(unittest.TestCase):
    def test_sdma_ring_state_machine(self) -> None:
        run_state_machine_as_test(
            SdmaRingStateMachine,
            settings=settings(max_examples=40, stateful_step_count=35, deadline=None),
        )


@given(bad_ring=st.sampled_from((0, 64, 128, 252, 257, 384, 500, 1020, -256)))
def test_plan_sdma_ring_submission_rejects_invalid_ring_sizes(bad_ring: int) -> None:
    with pytest.raises(ValueError, match="ring_bytes"):
        plan_sdma_ring_submission((1,), ring_bytes=bad_ring, wptr_bytes=0, rptr_bytes=0)


@given(
    ring_exp=st.integers(min_value=8, max_value=12),
    extra_dwords=st.integers(min_value=1, max_value=16),
)
def test_plan_sdma_ring_submission_rejects_oversized_or_empty_payloads(
    ring_exp: int,
    extra_dwords: int,
) -> None:
    ring_bytes = 1 << ring_exp
    with pytest.raises(ValueError, match="commands"):
        plan_sdma_ring_submission((), ring_bytes=ring_bytes, wptr_bytes=0, rptr_bytes=0)

    too_many_dwords = (ring_bytes // 8) + extra_dwords
    with pytest.raises(ValueError, match="half"):
        plan_sdma_ring_submission(
            (1,) * too_many_dwords,
            ring_bytes=ring_bytes,
            wptr_bytes=0,
            rptr_bytes=0,
        )
