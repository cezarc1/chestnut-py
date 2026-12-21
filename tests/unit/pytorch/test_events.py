import subprocess
import sys
import textwrap

_FAKE_CONTEXT = """
from __future__ import annotations

import gc
import sys
from collections.abc import Callable

import pytest
import torch

from chestnut_py import register_device


class FakeContext:
    def __init__(self) -> None:
        self.token = 0
        self.completed_token = 0
        self.record_calls = 0
        self.event_query_calls: list[int] = []
        self.event_wait_calls: list[int] = []
        self.query_calls = 0
        self.synchronize_calls = 0
        self.fail_record = False
        self.fail_event_query = False
        self.fail_event_wait = False
        self.fail_query = False
        self.fail_synchronize = False

    def submit(self) -> int:
        self.token += 1
        return self.token

    def complete(self, token: int | None = None) -> None:
        self.completed_token = self.token if token is None else token

    def record_event(self) -> int:
        self.record_calls += 1
        if self.fail_record:
            raise RuntimeError("injected event record failure")
        return self.token

    def event_query(self, token: int) -> bool:
        self.event_query_calls.append(token)
        if self.fail_event_query:
            raise RuntimeError("injected event query failure")
        return token <= self.completed_token

    def event_wait(self, token: int) -> None:
        self.event_wait_calls.append(token)
        if self.fail_event_wait:
            raise RuntimeError("injected event wait failure")
        self.complete(token)

    def query(self) -> bool:
        self.query_calls += 1
        if self.fail_query:
            raise RuntimeError("injected stream query failure")
        return self.token <= self.completed_token

    def synchronize(self) -> None:
        self.synchronize_calls += 1
        if self.fail_synchronize:
            raise RuntimeError("injected synchronize failure")
        self.complete()

    def __getattr__(self, name: str) -> Callable[..., object]:
        def unsupported(*args: object, **kwargs: object) -> object:
            raise AssertionError(f"unexpected fake-context call: {name}")

        return unsupported


context = FakeContext()
register_device(context)
"""


def _run_in_subprocess(source: str) -> None:
    result = subprocess.run(  # noqa: S603 - fixed interpreter and test-owned source
        [sys.executable, "-c", _FAKE_CONTEXT + textwrap.dedent(source)],
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_generic_and_factory_events_track_recorded_completion() -> None:
    _run_in_subprocess(
        """
        factories = (
            lambda: torch.Event(device="chestnut"),
            lambda: torch.chestnut.Event(),
        )
        for factory in factories:
            event = factory()
            token = context.submit()
            event.record()
            assert not event.query()
            assert context.event_query_calls[-1] == token
            context.complete(token)
            assert event.query()
            assert context.event_query_calls[-1] == token
        assert context.record_calls == 2
        """
    )


def test_unrecorded_events_do_not_touch_context() -> None:
    _run_in_subprocess(
        """
        for event in (torch.Event(device="chestnut"), torch.chestnut.Event()):
            assert event.query()
            event.wait()
            event.synchronize()
        assert context.record_calls == 0
        assert context.event_query_calls == []
        assert context.event_wait_calls == []
        assert context.query_calls == 0
        assert context.synchronize_calls == 0
        """
    )


def test_event_wait_and_synchronize_use_recorded_token() -> None:
    _run_in_subprocess(
        """
        event = torch.chestnut.Event()
        first = context.submit()
        event.record()
        event.wait()
        assert context.event_wait_calls == [first]
        assert event.query()

        second = context.submit()
        event.record()
        event.synchronize()
        assert context.event_wait_calls == [first, second]
        assert event.query()
        """
    )


def test_stream_and_device_synchronization_use_context() -> None:
    _run_in_subprocess(
        """
        stream = torch.accelerator.current_stream("chestnut")
        context.submit()
        assert not stream.query()
        context.complete()
        assert stream.query()

        token = context.submit()
        event = stream.record_event()
        assert not event.query()
        stream.wait_event(event)
        assert context.event_wait_calls[-1] == token
        assert event.query()

        context.submit()
        stream.synchronize()
        assert context.synchronize_calls == 1
        context.submit()
        torch.chestnut.synchronize()
        assert context.synchronize_calls == 2
        """
    )


def test_rerecord_versions_tokens_and_preserves_previous_on_failure() -> None:
    _run_in_subprocess(
        """
        event = torch.chestnut.Event()
        first = context.submit()
        event.record()
        second = context.submit()
        event.record()
        context.complete(first)
        assert not event.query()
        assert context.event_query_calls[-1] == second
        context.complete(second)
        assert event.query()

        context.submit()
        context.fail_record = True
        with pytest.raises(RuntimeError, match="injected event record failure"):
            event.record()
        context.fail_record = False
        assert event.query()
        assert context.event_query_calls[-1] == second
        """
    )


def test_event_record_destruction_balances_context_references() -> None:
    _run_in_subprocess(
        """
        baseline = sys.getrefcount(context)
        event = torch.chestnut.Event()
        assert sys.getrefcount(context) == baseline
        context.submit()
        event.record()
        recorded = sys.getrefcount(context)
        assert recorded == baseline + 1
        context.submit()
        event.record()
        assert sys.getrefcount(context) == recorded
        del event
        gc.collect()
        assert sys.getrefcount(context) == baseline
        """
    )


def test_event_uses_recording_context_after_context_replacement() -> None:
    _run_in_subprocess(
        """
        first = context
        token = first.submit()
        event = torch.chestnut.Event()
        event.record()

        second = FakeContext()
        register_device(second)
        assert not event.query()
        assert first.event_query_calls == [token]
        assert second.event_query_calls == []
        event.synchronize()
        assert first.event_wait_calls == [token]
        assert second.event_wait_calls == []

        second.submit()
        torch.chestnut.synchronize()
        assert first.synchronize_calls == 0
        assert second.synchronize_calls == 1
        """
    )


def test_event_timing_is_explicitly_unsupported() -> None:
    _run_in_subprocess(
        """
        start = torch.chestnut.Event(enable_timing=True, blocking=True, interprocess=True)
        end = torch.Event(device="chestnut", enable_timing=True)
        context.submit()
        start.record()
        context.submit()
        end.record()
        context.complete()
        with pytest.raises(RuntimeError, match="elapsed_time is unsupported"):
            start.elapsed_time(end)
        """
    )


def test_event_and_synchronization_errors_propagate() -> None:
    _run_in_subprocess(
        """
        stream = torch.accelerator.current_stream("chestnut")
        event = torch.chestnut.Event()
        context.fail_record = True
        with pytest.raises(RuntimeError, match="injected event record failure"):
            event.record()
        context.fail_record = False
        context.submit()
        event.record()

        context.fail_event_query = True
        with pytest.raises(RuntimeError, match="injected event query failure"):
            event.query()
        context.fail_event_query = False
        context.fail_event_wait = True
        with pytest.raises(RuntimeError, match="injected event wait failure"):
            event.wait()
        with pytest.raises(RuntimeError, match="injected event wait failure"):
            event.synchronize()
        context.fail_event_wait = False

        context.fail_query = True
        with pytest.raises(RuntimeError, match="injected stream query failure"):
            stream.query()
        context.fail_query = False
        context.fail_synchronize = True
        with pytest.raises(RuntimeError, match="injected synchronize failure"):
            stream.synchronize()
        with pytest.raises(RuntimeError, match="injected synchronize failure"):
            torch.chestnut.synchronize()
        """
    )
