"""How the NVIDIA hardware tests compare the card's output with a host reference.

The elementwise-spec and coverage hardware tests compare through these: ``exact`` for values the
reference gives exactly, ``relative`` for values that are no cancelling sum, ``bounded`` for a
sum, within a bound derived from its inputs. In each, a NaN or an infinity from the card counts as
outside, and a reference (or a bound) that is not finite fails the test as broken, never passes
it. ``not_falling`` counts the training steps whose loss is not below the one before, on the card
and on the CPU, a NaN loss counting as not falling.
"""

import itertools
from collections.abc import Callable

import torch

# How a check compares the card's output with the reference: (values outside, how compared).
Compare = Callable[[torch.Tensor, torch.Tensor], tuple[int, str]]


def _reference(want: torch.Tensor) -> None:
    """Refuse a reference that is not finite: that is a broken test, never a pass."""
    if want.is_floating_point():
        assert bool(want.isfinite().all()), "the reference holds a NaN or an infinity"


def exact(got: torch.Tensor, want: torch.Tensor) -> tuple[int, str]:
    """Every value equal: the grid's checks. A NaN or an infinity from the card is outside."""
    _reference(want)
    return int((~(got == want)).sum()), "exact"


def relative(rtol: float, atol: float) -> Compare:
    """Within rtol and atol: only for values that are no cancelling sum."""

    def compare(got: torch.Tensor, want: torch.Tensor) -> tuple[int, str]:
        _reference(want)
        close = torch.isclose(got.double(), want.double(), rtol=rtol, atol=atol)  # NaN: not
        return int((~close).sum()), f"rtol {rtol:g}, atol {atol:g}"

    return compare


def bounded(bound: torch.Tensor) -> Compare:
    """Within a bound derived from the inputs, per value; prints the worst error's share of it."""
    assert bool(bound.isfinite().all()), "the bound holds a NaN or an infinity"

    def compare(got: torch.Tensor, want: torch.Tensor) -> tuple[int, str]:
        _reference(want)
        error = (got.double() - want.double()).abs()
        outside = int((~(error <= bound)).sum())  # a NaN error is outside, not inside
        if not bool(got.isfinite().all()):
            return outside, "derived bound; an output is not finite"
        share = (error / bound).max().item()
        return outside, f"derived bound, worst error {share:.2e} of it"

    return compare


def not_falling(losses: list[tuple[float, float]]) -> int:
    """Count the steps, on each side (card, cpu), whose loss is not below the one before."""
    return sum(
        int(not later[side] < earlier[side])  # a NaN loss is not falling
        for earlier, later in itertools.pairwise(losses)
        for side in (0, 1)
    )


__all__ = ["Compare", "bounded", "exact", "not_falling", "relative"]
