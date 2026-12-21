import gc
import math
from typing import TYPE_CHECKING

import pytest
import torch

from chestnut_py import register_device
from chestnut_runtime import MemoryContext

if TYPE_CHECKING:
    from collections.abc import Generator

pytestmark = pytest.mark.hardware


@pytest.fixture(scope="module", autouse=True)
def context() -> "Generator[MemoryContext]":
    with MemoryContext.open(timeout=60.0) as opened:
        register_device(opened)
        yield opened
        gc.collect()


@pytest.mark.parametrize("size", [262_144, 262_147, 393_216, 589_824])
def test_large_fp32_mean_within_1e6_of_fp64(size: int) -> None:
    gen = torch.Generator().manual_seed(size)
    # Positive uniform, normal with cancellation, and skewed magnitudes.
    positive = 0.5 + torch.rand(size, generator=gen, dtype=torch.float32)
    normal = torch.randn(size, generator=gen, dtype=torch.float32) + 0.25
    skewed = torch.full((size,), 1.0e-1, dtype=torch.float32)
    skewed[0] = 1.0e6
    skewed[size // 2] = -1.0e6

    for label, tensor in (("positive", positive), ("normal", normal), ("skewed", skewed)):
        expected = float(tensor.double().mean().item())
        dev = tensor.to("chestnut")
        actual = float(dev.mean().item())
        del dev
        rel_err = abs(actual - expected) / max(abs(expected), 1e-12)
        assert rel_err <= 1e-6, (
            f"{label} (n={size}): actual={actual!r}, fp64={expected!r}, rel_err={rel_err:.3e}"
        )


def test_parallel_reduction_determinism_and_strided_multi_axis() -> None:
    gen = torch.Generator().manual_seed(42)
    x = torch.randn(8, 13, 384, generator=gen, dtype=torch.float32)
    dx = x.to("chestnut")

    first = dx.sum().cpu()
    second = dx.sum().cpu()
    assert torch.equal(first, second)

    # Transposed non-contiguous multi-axis reduction.
    t_cpu = x.transpose(1, 2)
    t_dev = dx.transpose(1, 2)
    for dims in ((0,), (1,), (2,), (0, 2), (0, 1)):
        for keepdim in (False, True):
            got = t_dev.mean(dim=dims, keepdim=keepdim).cpu()
            ref = t_cpu.double().mean(dim=dims, keepdim=keepdim).float()
            torch.testing.assert_close(got, ref, rtol=1e-6, atol=1e-6)
    del dx, t_dev


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_reduced_float_sum_and_mean_single_rounding(dtype: torch.dtype) -> None:
    gen = torch.Generator().manual_seed(7)
    x = (torch.randn(16, 512, generator=gen) * 0.5).to(dtype)
    dx = x.to("chestnut")
    torch.testing.assert_close(dx.sum().cpu(), x.sum(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dx.mean(dim=-1).cpu(), x.mean(dim=-1), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(
        dx.sum(dtype=torch.float32).cpu(),
        x.sum(dtype=torch.float32),
        rtol=1e-5,
        atol=1e-5,
    )
    del dx


def test_sum_preserves_inf_and_nan_under_compensated_accumulation() -> None:
    for values, expected_check in (
        ([1.0, math.inf, 2.0, 3.0], lambda v: math.isinf(v) and v > 0),
        ([1.0, -math.inf, 2.0, 3.0], lambda v: math.isinf(v) and v < 0),
        ([math.inf, -math.inf, 1.0], math.isnan),
        ([1.0, math.nan, 2.0], math.isnan),
    ):
        t = torch.tensor(values * 1500, dtype=torch.float32, device="chestnut")
        out = float(t.sum().item())
        del t
        assert expected_check(out), f"unexpected sum {out!r} for {values}"


@pytest.mark.parametrize("size", [17, 257, 10_003])
def test_amax_amin_argmax_argmin_ties_and_nan_across_splits(size: int) -> None:
    gen = torch.Generator().manual_seed(size)
    x = torch.randn(size, generator=gen, dtype=torch.float32)
    # Plant exact ties for max and min across split boundaries.
    x[5] = 999.0
    x[size - 3] = 999.0
    x[7] = -999.0
    x[size - 2] = -999.0
    dx = x.to("chestnut")

    assert float(dx.amax().item()) == 999.0
    assert float(dx.amin().item()) == -999.0
    assert int(dx.argmax().item()) == 5
    assert int(dx.argmin().item()) == 7
    del dx

    # Plant two NaNs: first NaN index must win for argmax/argmin, NaN propagates for amax/amin.
    x_nan = x.clone()
    first_nan = min(11, size - 4)
    second_nan = size - 1
    x_nan[first_nan] = math.nan
    x_nan[second_nan] = math.nan
    dx_nan = x_nan.to("chestnut")
    assert math.isnan(float(dx_nan.amax().item()))
    assert math.isnan(float(dx_nan.amin().item()))
    assert int(dx_nan.argmax().item()) == first_nan
    assert int(dx_nan.argmin().item()) == first_nan
    del dx_nan


def test_int64_and_bool_reductions_single_and_two_stage() -> None:
    gen = torch.Generator().manual_seed(99)
    ints = torch.randint(-50, 50, (10_000,), generator=gen, dtype=torch.int64)
    dints = ints.to("chestnut")
    assert int(dints.sum().item()) == int(ints.sum().item())
    assert int(dints.amax().item()) == int(ints.amax().item())
    assert int(dints.amin().item()) == int(ints.amin().item())
    assert int(dints.argmax().item()) == int(ints.argmax().item())
    assert int(dints.argmin().item()) == int(ints.argmin().item())
    del dints

    bools = ints > 0
    dbools = bools.to("chestnut")
    assert int(dbools.sum().item()) == int(bools.sum().item())
    assert bool(dbools.amax().item()) == bool(bools.amax().item())
    assert bool(dbools.amin().item()) == bool(bools.amin().item())
    del dbools
