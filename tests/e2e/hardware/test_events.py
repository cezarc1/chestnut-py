from typing import Protocol, cast

import pytest
import torch

from chestnut_py import register_device
from chestnut_runtime import MemoryContext


class _ChestnutBackend(Protocol):
    def Event(  # noqa: N802 - mirrors the PyTorch module factory
        self, *, enable_timing: bool, blocking: bool = False, interprocess: bool = False
    ) -> torch.Event: ...

    def synchronize(self) -> None: ...


def _backend() -> _ChestnutBackend:
    return cast("_ChestnutBackend", getattr(torch, "chestnut"))  # noqa: B009 - plugin module


def test_event_record_wait_query_and_stream_synchronization() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        stream = torch.accelerator.current_stream()
        unrecorded = torch.Event(device="chestnut", enable_timing=False)
        assert unrecorded.query()
        unrecorded.synchronize()

        a_cpu = torch.linspace(-0.5, 0.5, 512 * 512, dtype=torch.float32).reshape(512, 512)
        b_cpu = torch.linspace(0.25, -0.25, 512 * 512, dtype=torch.float32).reshape(512, 512)
        a = a_cpu.to("chestnut")
        b = b_cpu.to("chestnut")
        result = torch.mm(a, b)
        event = _backend().Event(enable_timing=False)
        returned = stream.record_event(event)
        assert returned is event
        assert context._persistent_vector is not None
        assert context._persistent_vector._pending_completion is not None

        event.wait(stream)
        stream.wait_event(event)
        event.synchronize()
        assert event.query()
        stream.synchronize()
        _backend().synchronize()
        assert stream.query()
        assert context.query()
        torch.testing.assert_close(result.cpu(), a_cpu @ b_cpu, rtol=1e-4, atol=1e-5)
        del result, event, unrecorded, a, b


def test_freed_buffer_reuse_is_stream_ordered() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        source_cpu = torch.linspace(-1, 1, 256 * 256, dtype=torch.float32).reshape(256, 256)
        buffer = source_cpu.to("chestnut")
        va = buffer.data_ptr()
        reader_output = torch.relu(buffer)  # queued: reads the buffer
        del buffer  # freed while the reader may still be queued
        replacement = torch.empty(256, 256, device="chestnut")
        assert replacement.data_ptr() == va
        replacement.fill_(2.5)  # a later kernel writes the reused memory
        torch.testing.assert_close(reader_output.cpu(), torch.relu(source_cpu), rtol=0, atol=0)
        torch.testing.assert_close(replacement.cpu(), torch.full((256, 256), 2.5), rtol=0, atol=0)

        host_reuse = torch.relu(replacement)
        del replacement
        overwritten_cpu = torch.linspace(2, 3, 256 * 256, dtype=torch.float32).reshape(256, 256)
        overwritten = overwritten_cpu.to("chestnut")  # a host write into reused memory waits
        assert overwritten.data_ptr() == va
        torch.testing.assert_close(host_reuse.cpu(), torch.full((256, 256), 2.5), rtol=0, atol=0)
        torch.testing.assert_close(overwritten.cpu(), overwritten_cpu, rtol=0, atol=0)
        del reader_output, host_reuse, overwritten


def test_event_elapsed_time_is_explicitly_unsupported() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        source = torch.linspace(-1, 1, 65, dtype=torch.float32).to("chestnut")
        start = _backend().Event(enable_timing=True)
        end = _backend().Event(enable_timing=True)
        start.record()
        result = torch.relu(source)
        end.record()
        end.synchronize()
        with pytest.raises(RuntimeError, match=r"timing|not supported|unsupported"):
            start.elapsed_time(end)
        torch.testing.assert_close(result.cpu(), torch.relu(source.cpu()), rtol=0, atol=0)
        del result, start, end, source
