import itertools

import pytest
from hypothesis import given
from hypothesis import strategies as st

from chestnut_runtime.completion_backoff import CompletionBackoff

_READ_SECONDS = 150e-6  # one 4-byte BAR0 read over USB, as measured on the RX 9060 rig
_OVERSLEEP = 1.5  # macOS returns from a short sleep about half as late again
_FULL_STEP_SECONDS = 0.3825  # full BF16 nanoGPT replay on that rig
_SMALL_STEP_SECONDS = 0.0126  # laptop-size nanoGPT replay
_MEASURED_RECOVERY_SECONDS = 0.025  # dense traffic needed before transfers are fast again
_POLICY = CompletionBackoff()


def _delay(now: float, duration: float) -> float:
    """Return the delay at ``now`` for work started at zero that took ``duration`` before."""
    return _POLICY.delay(now=now, started_at=0.0, duration=duration)


def _poll_until_done(
    *, run_seconds: float, duration: float, oversleep: float = _OVERSLEEP
) -> tuple[int, float, float]:
    """Poll a device that finishes at ``run_seconds`` and was expected to take ``duration``.

    Return the reads made, how late completion was seen, and when the last sleep ended.
    A read that began before the work finished reports it unfinished, and every sleep
    lasts ``oversleep`` times what was asked.
    """
    now = 0.0
    reads = 0
    awake_since = 0.0
    while True:
        began = now
        now += _READ_SECONDS
        reads += 1
        if began >= run_seconds:
            return reads, now - run_seconds, awake_since
        delay = _delay(now, duration)
        if delay > 0:
            now += oversleep * delay
            awake_since = now


def test_a_timed_wait_sleeps_half_of_the_quiet_time_left() -> None:
    quiet_until = _FULL_STEP_SECONDS - _POLICY.warm_seconds

    assert _delay(0.0, _FULL_STEP_SECONDS) == pytest.approx(quiet_until / 2)
    assert _delay(quiet_until - 0.010, _FULL_STEP_SECONDS) == pytest.approx(0.005)


def test_polling_is_flat_out_from_the_warm_up_until_the_work_is_seen_done() -> None:
    quiet_until = _FULL_STEP_SECONDS - _POLICY.warm_seconds
    shortest = _POLICY.min_sleep_seconds

    for now in (quiet_until, _FULL_STEP_SECONDS, 3 * _FULL_STEP_SECONDS):
        assert _delay(now, _FULL_STEP_SECONDS) == 0.0
    # The last sliver of quiet time is not worth a sleep that overshoots it.
    assert _delay(quiet_until - shortest, _FULL_STEP_SECONDS) == 0.0
    assert _delay(quiet_until - 2 * shortest, _FULL_STEP_SECONDS) == pytest.approx(shortest)


def test_the_shortest_sleep_is_exactly_the_minimum() -> None:
    # Binary fractions, so the boundary is exact.
    policy = CompletionBackoff(warm_seconds=0.25, min_sleep_seconds=0.125)

    assert policy.delay(now=0.5, started_at=0.0, duration=1.0) == 0.125
    assert policy.delay(now=0.5625, started_at=0.0, duration=1.0) == 0.0


def test_the_warm_up_covers_the_measured_recovery_with_room_to_spare() -> None:
    # On the RX 9060 rig a 20 ms warm-up left the full step 1.4 ms slower and 25 ms left
    # it 0.3 ms slower (artifacts/v0.2/completion-backoff-ab.json). Shortening this to
    # save reads costs step time: measure on a device before changing it.
    assert _POLICY.warm_seconds >= _MEASURED_RECOVERY_SECONDS * 1.5


def test_the_quiet_time_counts_from_when_the_work_started() -> None:
    # Started at 100.0 and expected to take 0.4 s; the host began waiting 0.1 s in.
    delay = _POLICY.delay(now=100.1, started_at=100.0, duration=0.4)

    assert delay == pytest.approx((100.4 - _POLICY.warm_seconds - 100.1) / 2)


def test_long_work_is_given_a_lead_in_proportion_to_its_length() -> None:
    # 40 ms is too thin a margin on ten seconds of work whose length varies a little.
    assert 10.0 * _POLICY.expected_margin > _POLICY.warm_seconds
    assert _delay(0.0, 10.0) == pytest.approx(10.0 * (1 - _POLICY.expected_margin) / 2)


@pytest.mark.parametrize("oversleep", [1.0, _OVERSLEEP, 1.9])
def test_the_full_training_step_is_polled_a_tenth_as_often_and_is_never_seen_late(
    oversleep: float,
) -> None:
    reads, late, awake_since = _poll_until_done(
        run_seconds=_FULL_STEP_SECONDS, duration=_FULL_STEP_SECONDS, oversleep=oversleep
    )

    assert reads < _FULL_STEP_SECONDS / _READ_SECONDS / 8
    assert late <= 2 * _READ_SECONDS
    # Polling has been flat out for the whole warm-up by the time the work finishes.
    assert _FULL_STEP_SECONDS - awake_since >= _POLICY.warm_seconds


def test_a_step_shorter_than_the_warm_up_is_never_slept_on() -> None:
    reads, late, awake_since = _poll_until_done(
        run_seconds=_SMALL_STEP_SECONDS, duration=_SMALL_STEP_SECONDS
    )

    assert _delay(0.0, _SMALL_STEP_SECONDS) == 0.0
    assert awake_since == 0.0
    assert reads == pytest.approx(_SMALL_STEP_SECONDS / _READ_SECONDS, abs=2)
    assert late <= 2 * _READ_SECONDS


def test_a_shorter_run_is_believed_at_once_and_a_longer_one_only_by_half_the_lead() -> None:
    assert _POLICY.learn(None, 0.4) == 0.4
    assert _POLICY.learn(0.4, 0.3) == 0.3
    assert _POLICY.learn(0.4, 0.401) == 0.401
    assert _POLICY.learn(0.4, 5.0) == pytest.approx(0.4 + _POLICY.warm_seconds / 2)
    assert _POLICY.learn(10.0, 50.0) == pytest.approx(10.0 * (1 + _POLICY.expected_margin / 2))


def test_two_slow_outliers_in_a_row_do_not_make_the_next_run_late() -> None:
    learned = _POLICY.learn(_FULL_STEP_SECONDS, 10 * _FULL_STEP_SECONDS)
    learned = _POLICY.learn(learned, 10 * _FULL_STEP_SECONDS)

    _, late, _ = _poll_until_done(run_seconds=_FULL_STEP_SECONDS, duration=learned)

    assert learned > _FULL_STEP_SECONDS
    assert late <= 2 * _READ_SECONDS


def test_an_expectation_that_is_too_long_is_corrected_within_a_few_runs() -> None:
    learned = 2 * _FULL_STEP_SECONDS
    lates: list[float] = []

    for _ in range(12):
        _, late, _ = _poll_until_done(run_seconds=_FULL_STEP_SECONDS, duration=learned)
        lates.append(late)
        learned = _POLICY.learn(learned, _FULL_STEP_SECONDS + late)

    # The first run is seen late by a share of the error, each later run by less.
    assert 0.01 < lates[0] <= _OVERSLEEP * _FULL_STEP_SECONDS / 2
    assert all(later < earlier for earlier, later in itertools.pairwise(lates[:4]))
    assert all(late <= 2 * _READ_SECONDS for late in lates[4:])


@given(
    run_seconds=st.floats(min_value=0.0, max_value=2.0),
    error=st.floats(min_value=-0.9, max_value=1.0),
    oversleep=st.floats(min_value=1.0, max_value=1.9),
)
def test_completion_is_seen_late_only_by_half_of_how_early_it_came(
    run_seconds: float, error: float, oversleep: float
) -> None:
    duration = max(run_seconds * (1 + error), 1e-6)

    _, late, _ = _poll_until_done(run_seconds=run_seconds, duration=duration, oversleep=oversleep)

    early = max(0.0, duration - _POLICY.lead(duration) - run_seconds)
    assert late <= oversleep * early / 2 + 2 * _READ_SECONDS + 1e-12


@given(
    now=st.floats(min_value=0.0, max_value=100.0),
    started_at=st.floats(min_value=-100.0, max_value=100.0),
    duration=st.floats(min_value=1e-6, max_value=100.0),
)
def test_a_delay_is_zero_or_long_enough_to_be_worth_sleeping(
    now: float, started_at: float, duration: float
) -> None:
    delay = _POLICY.delay(now=now, started_at=started_at, duration=duration)

    assert delay == 0.0 or delay >= _POLICY.min_sleep_seconds
