import unittest
from typing import TYPE_CHECKING

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    invariant,
    precondition,
    rule,
    run_state_machine_as_test,
)
from typing_extensions import override

from chestnut_pci.usb_session import _open_byte_view
from chestnut_runtime import AMD_QUEUE_VIRTUAL_ADDRESS, encode_dispatch
from chestnut_runtime.amd_page_tables import PAGE_TABLE_SIZE
from chestnut_runtime.amd_persistent_vector import (
    AMD_PERSISTENT_VECTOR_IMAGE_SLOT_COUNT,
    AMD_PERSISTENT_VECTOR_IMAGE_SLOT_SIZE,
    AmdPersistentVectorController,
)
from chestnut_runtime.amd_stream import AMD_STREAM_KERNARG_SLOT_SIZE, KernargRing
from chestnut_runtime.stream_options import StreamOptions
from tests.unit.runtime.test_amd_persistent_vector import (
    _BAR0_BASE,
    _IMAGE_PHYSICAL,
    _KERNARG_PHYSICAL,
    _assert_released,
    _execute_add,
    _harness,
    _kernel,
    _LaggingSession,
)

if TYPE_CHECKING:
    from chestnut_pci.usb_session import ReadableBuffer

# The image follows the ring and the pointer, EOP, and completion pages.
_IMAGE_VIRTUAL = (
    AMD_QUEUE_VIRTUAL_ADDRESS + AmdPersistentVectorController.ring_size + 3 * PAGE_TABLE_SIZE
)
_DEQUEUE_RESET = 2
# One more distinct image than there are slots forces a slot-exhaustion recycle.
_PRIME_KERNEL_COUNT = AMD_PERSISTENT_VECTOR_IMAGE_SLOT_COUNT + 1


class PersistentVectorStateMachine(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.harness = _harness(complete=False)
        self.pending: int | None = None
        self.completion_published = False
        self.issued: list[int] = []
        self.completed: set[int] = {0}
        self.submission_wptrs: list[int] = []
        self.image_offsets: dict[int, int] = {}
        self.next_kernel_id = 0
        self.recycle_count = 0
        self._reset_count = 0
        self.closed = False

    def _dequeue_reset_count(self) -> int:
        event = (
            "write",
            self.harness.fake.dequeue_address,
            _DEQUEUE_RESET.to_bytes(4, "little"),
        )
        return self.harness.fake.events.count(event)

    def _record_recycles(self) -> None:
        reset_count = self._dequeue_reset_count()
        assert reset_count >= self._reset_count
        if reset_count == self._reset_count:
            return
        assert reset_count == self._reset_count + 1
        self._reset_count = reset_count
        self.recycle_count += 1
        self.image_offsets.clear()

    @precondition(
        lambda self: not self.closed and (self.pending is None or self.completion_published)
    )
    @rule(element_count=st.integers(1, 1024))
    def dispatch_distinct_kernel(self, element_count: int) -> None:
        dispatch_count = _PRIME_KERNEL_COUNT if not self.issued else 1
        for _ in range(dispatch_count):
            if self.pending is not None and not self.completion_published:
                self.harness.fake.store(
                    self.harness.fake.completion_address,
                    self.pending.to_bytes(4, "little"),
                )
                self.completion_published = True
            self._dispatch_one(element_count)
        if dispatch_count == _PRIME_KERNEL_COUNT:
            assert self.next_kernel_id == _PRIME_KERNEL_COUNT
            assert self.recycle_count >= 1

    def _dispatch_one(self, element_count: int) -> None:
        kernel_id = self.next_kernel_id
        self.next_kernel_id += 1
        kernel = _kernel(image=bytes([kernel_id]) * 512)
        previous_pending = self.pending
        first_new_event = len(self.harness.fake.events)
        doorbells_before = len(self.harness.fake.doorbell_wptrs)

        result = _execute_add(
            self.harness,
            kernel,
            element_count=element_count,
            wait=False,
        )

        token = result.dispatch.completion_value
        self.issued.append(token)
        self.submission_wptrs.append(result.wptr)
        self.pending = token
        self.completion_published = False
        if previous_pending is not None:
            self.completed.add(previous_pending)
        self._record_recycles()

        assert token == (self.issued[-2] + 1 if len(self.issued) > 1 else 1)
        assert len(self.harness.fake.doorbell_wptrs) == doorbells_before + 1
        image_offset = result.dispatch.program_base - _IMAGE_VIRTUAL
        expected_offset = self.image_offsets.get(kernel_id)
        if expected_offset is None:
            expected_offset = len(self.image_offsets) * AMD_PERSISTENT_VECTOR_IMAGE_SLOT_SIZE
            self.image_offsets[kernel_id] = expected_offset
        assert image_offset == expected_offset
        assert (
            0
            <= image_offset
            < AMD_PERSISTENT_VECTOR_IMAGE_SLOT_COUNT * AMD_PERSISTENT_VECTOR_IMAGE_SLOT_SIZE
        )
        image_address = _BAR0_BASE + _IMAGE_PHYSICAL + image_offset
        assert self.harness.fake.load(image_address, len(kernel.image)) == kernel.image
        assert result.wptr == self.harness.fake.doorbell_wptrs[-1]
        assert len(encode_dispatch(result.dispatch)) <= result.wptr

        if previous_pending is not None:
            new_events = self.harness.fake.events[first_new_event:]
            completion_read = ("read", self.harness.fake.completion_address, 4)
            read_index = new_events.index(completion_read)
            doorbell_index = next(
                index
                for index, event in enumerate(new_events)
                if event[0] == "write" and event[1] == self.harness.fake.doorbell_address
            )
            assert read_index < doorbell_index

    @precondition(
        lambda self: not self.closed and self.pending is not None and not self.completion_published
    )
    @rule()
    def publish_pending_completion(self) -> None:
        assert self.pending is not None
        self.harness.fake.store(
            self.harness.fake.completion_address,
            self.pending.to_bytes(4, "little"),
        )
        self.completion_published = True

    @precondition(lambda self: not self.closed and self.pending is not None)
    @rule()
    def wait_for_pending(self) -> None:
        assert self.pending is not None
        self.harness.fake.store(
            self.harness.fake.completion_address,
            self.pending.to_bytes(4, "little"),
        )
        doorbells_before = list(self.harness.fake.doorbell_wptrs)
        self.harness.controller.event_wait(self.pending)
        assert self.harness.fake.doorbell_wptrs == doorbells_before
        self.completed.add(self.pending)
        self.pending = None
        self.completion_published = False

    @precondition(lambda self: not self.closed and bool(self.issued))
    @rule()
    def query(self) -> None:
        doorbells_before = list(self.harness.fake.doorbell_wptrs)
        if self.pending is None:
            assert self.harness.controller.query()
        elif self.completion_published:
            assert self.harness.controller.query()
            self.completed.add(self.pending)
            self.pending = None
            self.completion_published = False
        else:
            assert not self.harness.controller.query()
        assert self.harness.fake.doorbell_wptrs == doorbells_before

    @precondition(lambda self: not self.closed and self.pending is None and bool(self.issued))
    @rule()
    def recycle(self) -> None:
        self.harness.controller._recycle()
        self._record_recycles()
        assert self.harness.controller.record_event() == self.issued[-1]
        for token in self.issued:
            assert self.harness.controller.event_query(token)

    @invariant()
    def tokens_and_doorbells_match_the_model(self) -> None:
        if self.closed:
            return
        latest = self.issued[-1] if self.issued else 0
        assert self.harness.controller.record_event() == latest
        assert self.harness.fake.doorbell_wptrs == self.submission_wptrs
        for token in self.issued:
            if token == self.pending and self.completion_published:
                continue
            expected = token in self.completed or token < latest
            assert self.harness.controller.event_query(token) == expected
        with pytest.raises(ValueError, match="event token"):
            self.harness.controller.event_query(latest + 1)

    @override
    def teardown(self) -> None:
        if self.closed:
            return
        self.harness.fake.store(
            self.harness.fake.completion_address,
            self.next_kernel_id.to_bytes(4, "little"),
        )
        self.harness.controller.close()
        self.closed = True
        _assert_released(self.harness)
        events_after_close = list(self.harness.fake.events)
        self.harness.controller.close()
        assert self.harness.fake.events == events_after_close


class TestPersistentVectorStateMachine(unittest.TestCase):
    def test_persistent_vector_model(self) -> None:
        run_state_machine_as_test(
            PersistentVectorStateMachine,
            settings=settings(stateful_step_count=14, deadline=None),
        )


_ASYNC_SLOTS = 3


class _SlotAuditingSession(_LaggingSession):
    def __init__(self) -> None:
        super().__init__()
        self.slot_writes: list[tuple[int, int]] = []

    @override
    def pcie_mem_write(self, address: int, data: "ReadableBuffer") -> None:
        if isinstance(data, bytes):
            raw = data
        else:
            with _open_byte_view(data, writable=False) as view:
                raw = bytes(view)
        offset = address - (_BAR0_BASE + _KERNARG_PHYSICAL)
        if 0 <= offset < _ASYNC_SLOTS * AMD_STREAM_KERNARG_SLOT_SIZE:
            self.slot_writes.append((offset // AMD_STREAM_KERNARG_SLOT_SIZE, self.completed))
        super().pcie_mem_write(address, raw)


class AsyncStreamStateMachine(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.fake = _SlotAuditingSession()
        self.harness = _harness(
            options=StreamOptions(async_submit=True, host_flush_requires_idle=False),
            fake=self.fake,
        )
        controller = self.harness.controller
        controller._kernargs = KernargRing(
            controller._kernargs.base_virtual,
            0,
            _ASYNC_SLOTS,
            AMD_STREAM_KERNARG_SLOT_SIZE,
        )
        self.slot_owner: dict[int, int] = {}
        self.issued: list[int] = []
        self.last_floor = 0

    @rule(element_count=st.integers(1, 256))
    def submit_async(self, element_count: int) -> None:
        result = _execute_add(self.harness, element_count=element_count, wait=False)
        slot, completed_at_write = self.fake.slot_writes[-1]
        assert self.slot_owner.get(slot, 0) <= completed_at_write
        self.slot_owner[slot] = result.dispatch.completion_value
        self.issued.append(self.harness.controller.record_event())

    @rule(progress=st.integers(0, 4))
    def complete_some(self, progress: int) -> None:
        target = min(len(self.fake.submitted), self.fake.completed + progress)
        if target > self.fake.completed:
            self.fake.finish_through(self.fake.submitted[target - 1])

    @precondition(lambda self: bool(self.issued))
    @rule(data=st.data())
    def wait_event(self, data: st.DataObject) -> None:
        token = data.draw(st.sampled_from(self.issued))
        self.harness.controller.event_wait(token)
        assert self.harness.controller.event_query(token)

    @invariant()
    def timeline_is_monotonic_and_events_agree(self) -> None:
        floor = self.harness.controller._completed_floor
        assert floor >= self.last_floor
        self.last_floor = floor
        for token in self.issued:
            if token <= self.fake.completed:
                assert self.harness.controller.event_query(token)

    @override
    def teardown(self) -> None:
        self.harness.controller.synchronize()
        self.harness.controller.close()
        _assert_released(self.harness)


class TestAsyncStreamStateMachine(unittest.TestCase):
    def test_async_stream_model(self) -> None:
        run_state_machine_as_test(
            AsyncStreamStateMachine,
            settings=settings(stateful_step_count=24, deadline=None),
        )
