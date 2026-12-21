import pytest

from chestnut_pci import (
    ASM24_SRAM_SLOT_SIZE,
    GateNotSeenError,
    GatePacer,
    GateSighting,
    ReaderPosition,
    ReaderStoppedError,
    stream_through_ring,
)


class Recorder:
    """A dock and a reader that only keep score."""

    def __init__(self, ring: int) -> None:
        self.ring = ring
        self.events: list[tuple[str, int]] = []
        self.armed: list[int] = []
        self.sent = 0
        self.consumed = 0

    def arm(self, slot: int) -> None:
        # A ring position may be armed again only after the reader has read its last contents.
        assert slot < self.ring or slot - self.ring < self.consumed, f"slot {slot} armed too early"
        assert len(self.armed) - self.sent < self.ring, "more slots armed than the ring holds"
        self.armed.append(slot)
        self.events.append(("arm", slot))

    def send(self, slot: int) -> None:
        assert self.armed[self.sent] == slot, "data must go to the oldest armed slot"
        self.sent += 1
        self.events.append(("send", slot))

    def wait_for_gate(self, slot: int) -> None:
        assert self.armed[self.sent] == slot, "the gate is the oldest unfilled slot"
        assert self.sent == slot, "the gate is the oldest unfilled slot"
        self.consumed = slot  # held at the gate: everything before it has been read
        self.events.append(("gate", slot))

    def start(self) -> None:
        self.events.append(("start", -1))

    def run(self, total: int) -> None:
        stream_through_ring(
            total,
            self.ring,
            arm=self.arm,
            send=self.send,
            wait_for_gate=self.wait_for_gate,
            start=self.start,
        )

    def of_kind(self, kind: str) -> list[int]:
        return [slot for event, slot in self.events if event == kind]


@pytest.mark.parametrize("total", [1, 2, 9, 10, 11, 19, 20, 100, 3911])
def test_stream_through_ring_sends_every_slot_once_in_order_and_never_arms_a_slot_still_unread(
    total: int,
) -> None:
    recorder = Recorder(10)
    recorder.run(total)
    assert recorder.of_kind("send") == list(range(total))
    assert recorder.of_kind("arm") == list(range(total))
    kinds = [kind for kind, _ in recorder.events]
    assert kinds.count("start") == 1
    assert kinds.index("start") == min(total, 10)  # the reader starts once the first ring is armed
    assert "send" not in kinds[: kinds.index("start")]


def test_stream_through_ring_of_a_64_mb_image_uses_one_gate_per_nine_slots() -> None:
    recorder = Recorder(10)
    recorder.run(3911)
    gates = recorder.of_kind("gate")
    assert gates[:3] == [9, 18, 27]
    assert len(gates) == 434


def test_stream_through_ring_needs_a_ring_of_at_least_two_slots() -> None:
    recorder = Recorder(1)
    with pytest.raises(ValueError, match="at least two slots"):
        recorder.run(5)
    assert recorder.events == []


def test_stream_through_ring_refuses_a_negative_total() -> None:
    recorder = Recorder(4)
    with pytest.raises(ValueError, match="total"):
        recorder.run(-1)
    assert recorder.events == []


@pytest.mark.parametrize(("ring", "total"), [(2, 7), (3, 10), (3, 3), (2, 1)])
def test_stream_through_ring_keeps_its_promises_with_small_rings(ring: int, total: int) -> None:
    recorder = Recorder(ring)
    recorder.run(total)
    assert recorder.of_kind("send") == list(range(total))
    assert recorder.sent == len(recorder.armed) == total


Look = ReaderPosition | None


class Reader:
    """A reader whose registers are scripted: one entry per look, the last one repeating.

    An entry of None is a look the card gave no answer to.
    """

    def __init__(
        self,
        looks: list[Look],
        *,
        tick: float = 0.01,
        owed_value: int | None = 0x1234,
    ) -> None:
        self.looks = looks
        self.now = 0.0
        self.tick = tick
        self.count = 0
        self.owed_value = owed_value
        self.settled = 0

    def look(self) -> Look:
        self.count += 1
        return self.looks[min(self.count, len(self.looks)) - 1]

    def settle(self) -> int | None:
        self.settled += 1
        return self.owed_value

    def clock(self) -> float:
        self.now += self.tick
        return self.now


GATE = 0x264000
ELSEWHERE = ReaderPosition(busy=True, base=0x240000, offset=0, halted=False)
HELD = ReaderPosition(busy=True, base=GATE, offset=0, halted=False)


def pacer(reader: Reader) -> GatePacer:
    return GatePacer(
        reader.look,
        reader.settle,
        first_wait_s=10.0,
        wait_s=5.0,
        clock=reader.clock,
    )


def test_the_reader_is_held_when_its_register_names_the_gate_twice_running() -> None:
    reader = Reader([ELSEWHERE, HELD, ELSEWHERE, HELD, HELD])
    watch = pacer(reader)
    assert watch.wait(GATE) is GateSighting.SEEN
    assert reader.count == 5
    assert not watch.pending


def test_the_gate_is_also_recognised_as_base_plus_offset_and_anywhere_in_the_slot() -> None:
    base_plus_offset = ReaderPosition(busy=True, base=0x200000, offset=0x64000, halted=False)
    late_in_slot = ReaderPosition(
        busy=True, base=GATE + ASM24_SRAM_SLOT_SIZE - 0x100, offset=0, halted=False
    )
    assert pacer(Reader([base_plus_offset])).wait(GATE) is GateSighting.SEEN
    assert pacer(Reader([late_in_slot])).wait(GATE) is GateSighting.SEEN


def test_the_next_slot_is_not_the_gate() -> None:
    next_slot = ReaderPosition(busy=True, base=GATE + ASM24_SRAM_SLOT_SIZE, offset=0, halted=False)
    with pytest.raises(GateNotSeenError):
        pacer(Reader([next_slot])).wait(GATE)


def test_a_card_that_gives_no_answer_is_held_and_its_answer_is_still_owed() -> None:
    reader = Reader([ELSEWHERE, ELSEWHERE, None])
    watch = pacer(reader)
    assert watch.wait(GATE) is GateSighting.SILENT
    assert reader.count == 3
    assert watch.pending


def test_once_the_gates_data_is_sent_the_owed_answer_is_collected() -> None:
    reader = Reader([None])
    watch = pacer(reader)
    watch.wait(GATE)
    watch.released()
    assert reader.settled == 1
    assert not watch.pending
    assert watch.owed_value == 0x1234
    watch.released()  # nothing owed: nothing collected
    assert reader.settled == 1


def test_a_card_still_silent_after_its_gate_was_released_stops_the_stream() -> None:
    reader = Reader([None], owed_value=None)
    watch = pacer(reader)
    watch.wait(GATE)
    with pytest.raises(GateNotSeenError, match="still gives no answer"):
        watch.released()


def test_a_copy_that_is_not_in_progress_does_not_count_as_held() -> None:
    reader = Reader([ReaderPosition(busy=False, base=GATE, offset=0, halted=False)])
    with pytest.raises(GateNotSeenError):
        pacer(reader).wait(GATE)
    assert reader.now > 10.0


def test_a_gate_never_seen_stops_the_stream_and_never_goes_on_by_guesswork() -> None:
    reader = Reader([ELSEWHERE])
    watch = pacer(reader)
    with pytest.raises(GateNotSeenError, match="0x264000"):
        watch.wait(GATE)
    assert 10.0 < reader.now < 10.2  # the first gate is given longer


def test_later_gates_are_given_less_time_than_the_first() -> None:
    reader = Reader([HELD, HELD])
    watch = pacer(reader)
    watch.wait(GATE)
    reader.looks = [ELSEWHERE]
    before = reader.now
    with pytest.raises(GateNotSeenError):
        watch.wait(0x268000)
    assert 5.0 < reader.now - before < 5.2


def test_a_halted_reader_stops_the_wait() -> None:
    halted = ReaderPosition(busy=False, base=0, offset=0, halted=True)
    with pytest.raises(ReaderStoppedError):
        pacer(Reader([ELSEWHERE, halted])).wait(GATE)


def test_the_pacer_remembers_the_last_look() -> None:
    reader = Reader([ELSEWHERE, HELD, HELD])
    watch = pacer(reader)
    assert watch.last is None
    watch.wait(GATE)
    assert watch.last == HELD
    assert watch.gates == 1


@pytest.mark.parametrize(("first_wait_s", "wait_s"), [(0.0, 1.0), (1.0, -1.0)])
def test_the_pacer_refuses_waits_that_are_not_positive(first_wait_s: float, wait_s: float) -> None:
    reader = Reader([HELD])
    with pytest.raises(ValueError, match="wait"):
        GatePacer(reader.look, reader.settle, first_wait_s=first_wait_s, wait_s=wait_s)
