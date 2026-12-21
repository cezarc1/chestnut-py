from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CompletionBackoff:
    """Decide how long to stay off the bus while work of a known length runs.

    Polling flat out costs one USB round trip per read for as long as the GPU runs,
    but it is also what keeps the USB path fast: after a quiet stretch every transfer
    is slower until about 25 ms of dense traffic has passed (measured on the RX 9060
    rig, artifacts/v0.2/completion-backoff-ab.json). So a wait is quiet only while the
    work cannot be done yet, and flat out again early enough to be fast when it is.
    Work of unknown length is polled flat out throughout.
    """

    # Flat-out polling this long before the work is due makes up for the quiet stretch.
    warm_seconds: float = 0.040
    # Long work varies by more than the warm-up, so its lead is a share of its length.
    expected_margin: float = 1 / 32
    # A shorter sleep overshoots by half of what it asks for.
    min_sleep_seconds: float = 0.0005

    def lead(self, duration: float) -> float:
        """Return how long before work of ``duration`` is due polling must be flat out."""
        return max(self.warm_seconds, duration * self.expected_margin)

    def delay(self, *, now: float, started_at: float, duration: float) -> float:
        """Return the seconds to sleep before the next read; zero means read at once.

        The work began at ``started_at`` and took ``duration`` the last time. That only has
        to be a lower bound: work that cannot finish sooner may be left alone until then.
        """
        quiet_until = started_at + duration - self.lead(duration)
        # Half of what is left: an early finish is seen within about half of how early
        # it was, and a sleep that runs up to twice as long as asked still ends in time.
        half = (quiet_until - now) / 2
        return half if half >= self.min_sleep_seconds else 0.0

    def learn(self, previous: float | None, measured: float) -> float:
        """Return the duration to expect next time, given how long the work just took.

        Expecting too little only costs reads; expecting too much costs wall time. So a
        shorter run is believed at once, and a longer one raises the expectation by half
        the lead at most, which keeps two slow outliers from making the next run late.
        """
        if previous is None:
            return measured
        return min(measured, previous + self.lead(previous) / 2)
