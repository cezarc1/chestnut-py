import statistics
import time
import traceback
from dataclasses import dataclass

import torch

from chestnut_py import register_device
from chestnut_runtime import MemoryContext

D = "chestnut"
_SIZE = 2048
# About 4.5 ms each on the RX 9060, so one replay runs for a third of a second.
_MATMULS = 72
_REPLAYS = 8
_TIMEOUT_SECONDS = 30.0
# The graph has to outlast the warm-up several times over for a quiet stretch to exist.
_MIN_REPLAY_SECONDS = 0.15
# A timed replay is polled flat out only for its warm-up; this graph runs for much longer.
_MAX_TIMED_POLL_SHARE = 0.5
# Seeing completion late would show as a slower replay; run-to-run noise is well under this.
_MAX_SLOWDOWN = 1.05


@dataclass(frozen=True, slots=True)
class _Run:
    results: tuple[torch.Tensor, ...]
    polls: tuple[int, ...]
    seconds: tuple[float, ...]

    @property
    def timed_polls(self) -> float:
        """Polls per replay once the graph has been timed by its first replay."""
        return statistics.median(self.polls[1:])

    @property
    def timed_seconds(self) -> float:
        return statistics.median(self.seconds[1:])


def _replay_matmul_chain() -> _Run:
    generator = torch.Generator().manual_seed(20261217)
    start = torch.randn((_SIZE, _SIZE), generator=generator)
    # Scaled so a product of these keeps its magnitude.
    weight = torch.randn((_SIZE, _SIZE), generator=generator) / _SIZE**0.5
    results: list[torch.Tensor] = []
    polls: list[int] = []
    seconds: list[float] = []
    with MemoryContext.open(timeout=_TIMEOUT_SECONDS) as context:
        register_device(context)
        failure = None
        # Format failures as text so traceback frames do not retain device tensors across close().
        try:
            x, w = start.to(D), weight.to(D)
            graph = torch.accelerator.Graph()
            with graph:
                hidden = x
                for _ in range(_MATMULS):
                    hidden = hidden @ w
            for _ in range(_REPLAYS):
                before = context.stream_counters()
                began = time.perf_counter()
                graph.replay()
                context.synchronize()
                seconds.append(time.perf_counter() - began)
                polls.append(context.stream_counters().diff(before).completion_polls)
                results.append(hidden.cpu())
            graph.reset()
            del x, w, hidden
        except Exception:  # noqa: BLE001 - re-raised below without the frames
            failure = traceback.format_exc()
        if failure is not None:
            raise AssertionError(failure)
    return _Run(tuple(results), tuple(polls), tuple(seconds))


def test_a_timed_replay_is_polled_far_less_and_finishes_no_later_with_identical_results() -> None:
    run = _replay_matmul_chain()
    # Nothing says how long the first replay takes, so it is polled flat out: the reference.
    flat_out_polls, flat_out_seconds = run.polls[0], run.seconds[0]
    summary = (
        f"flat out: {flat_out_seconds * 1e3:.1f} ms and {flat_out_polls} polls per replay; "
        f"quiet: {run.timed_seconds * 1e3:.1f} ms and {run.timed_polls:.0f} polls"
    )
    print(summary)  # noqa: T201 - the measured numbers are the evidence in the suite log

    assert flat_out_seconds >= _MIN_REPLAY_SECONDS, summary
    # Every replay computes the same thing; waiting differently must not change it.
    assert torch.isfinite(run.results[0]).all()
    for result in run.results[1:]:
        assert torch.equal(result, run.results[0])
    # Every later replay stays off the bus until the warm-up.
    assert max(run.polls[1:]) < flat_out_polls * _MAX_TIMED_POLL_SHARE, summary
    assert run.timed_seconds <= flat_out_seconds * _MAX_SLOWDOWN, summary
