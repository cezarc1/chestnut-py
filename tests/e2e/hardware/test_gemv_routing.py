import copy
import gc
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
import torch
import torch.nn.functional as F  # noqa: N812 - PyTorch's conventional alias

from chestnut_py import _generic, register_device
from chestnut_runtime import DEFAULT_STREAM_OPTIONS, GEMV_MAX_K, MemoryContext

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

D = "chestnut"
_RTOL = 1.6e-2
_ATOL = 1e-2
_FP32_RTOL = 1e-5
_FP32_ATOL = 1e-4
_DTYPES = (torch.bfloat16, torch.float16)
# (n, k): the decoder's MLP up projection 2048 -> 6144, and an odd size.
_SHAPES = ((6144, 2048), (1003, 517))


@pytest.fixture(scope="module", autouse=True)
def context() -> "Generator[MemoryContext]":
    with MemoryContext.open(
        timeout=60.0, stream_options=replace(DEFAULT_STREAM_OPTIONS, trace=True)
    ) as opened:
        register_device(opened)
        yield opened
        gc.collect()


def _kernels(context: MemoryContext, run: "Callable[[], torch.Tensor]") -> tuple[torch.Tensor, str]:
    """Run ``run`` and return its result and the one multiply kernel it launched."""
    trace = context.stream_trace()
    before = 0 if trace is None else len(trace.records())
    result = run()
    context.synchronize()
    trace = context.stream_trace()
    assert trace is not None
    launched = [r.kernel for r in trace.records()[before:]]
    multiplies = [name for name in launched if name in {"GEMV", "WMMA_MATMUL"}]
    assert len(multiplies) == 1, launched
    return result, multiplies[0]


def _generator(n: int, k: int, dtype: torch.dtype) -> torch.Generator:
    return torch.Generator().manual_seed(n * 100_003 + k * 7 + (dtype is torch.float16))


def _product(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Return ``x @ w.T`` on the CPU with FP32 sums and one rounding."""
    return (x.float() @ w.float().T).to(x.dtype)


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
@pytest.mark.parametrize(("n", "k"), _SHAPES, ids=str)
def test_one_row_multiplies_take_gemv_and_match_cpu(
    context: MemoryContext, dtype: torch.dtype, n: int, k: int
) -> None:
    generator = _generator(n, k, dtype)
    w = torch.randn(n, k, generator=generator).to(dtype)
    x = torch.randn(1, k, generator=generator).to(dtype)
    bias = torch.randn(n, generator=generator).to(dtype)
    wd, xd, biasd = w.to(D), x.to(D), bias.to(D)
    expected = _product(x, w)
    cases: dict[str, tuple[Callable[[], torch.Tensor], torch.Tensor]] = {
        "linear": (lambda: F.linear(xd, wd), expected),
        "x @ W.T": (lambda: xd @ wd.T, expected),
        "mm": (lambda: torch.mm(xd, wd.t()), expected),
        "addmm": (lambda: torch.addmm(biasd, xd, wd.t()), expected + bias),
    }
    for name, (run, wanted) in cases.items():
        actual, kernel = _kernels(context, run)
        assert kernel == "GEMV", name
        torch.testing.assert_close(actual.cpu(), wanted, rtol=_RTOL, atol=_ATOL, msg=name)

    actual, kernel = _kernels(
        context, lambda: _generic.wmma_matmul(xd, wd.T, out_dtype=torch.float32)
    )
    assert kernel == "GEMV"
    torch.testing.assert_close(
        actual.cpu(), x.float() @ w.float().T, rtol=_FP32_RTOL, atol=_FP32_ATOL
    )


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_decoder_linear_on_a_one_token_input_takes_gemv(
    context: MemoryContext, dtype: torch.dtype
) -> None:
    # The decoder's call: torch.nn.Linear on a (batch 1, one token, hidden) activation.
    n, k = 6144, 2048
    generator = _generator(n, k, dtype)
    linear = torch.nn.Linear(k, n, bias=False, dtype=dtype)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(n, k, generator=generator))
    device_linear = copy.deepcopy(linear).to(D)
    x = torch.randn(1, 1, k, generator=generator).to(dtype)
    with torch.inference_mode():
        actual, kernel = _kernels(context, lambda: device_linear(x.to(D)))
    assert kernel == "GEMV"
    assert actual.shape == (1, 1, n)
    expected = _product(x[0], linear.weight.detach())[None]
    torch.testing.assert_close(actual.cpu(), expected, rtol=_RTOL, atol=_ATOL)


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_other_layouts_stay_on_wmma_and_match_cpu(
    context: MemoryContext, dtype: torch.dtype
) -> None:
    n, k = 1003, 517
    generator = _generator(n, k, dtype)
    w = torch.randn(n, k, generator=generator).to(dtype)
    x33 = torch.randn(33, k, generator=generator).to(dtype)
    x = x33[:1]
    column_major = w.t().contiguous().t()
    spread = torch.randn(1, 2 * k, generator=generator).to(dtype)
    x3 = torch.randn(2, 1, k, generator=generator).to(dtype)
    w3 = torch.randn(2, n, k, generator=generator).to(dtype)
    wide = GEMV_MAX_K + 1
    wide_w = torch.randn(64, wide, generator=generator).to(dtype)
    wide_x = torch.randn(1, wide, generator=generator).to(dtype)
    wd = w.to(D)
    cases: dict[str, tuple[Callable[[], torch.Tensor], torch.Tensor]] = {
        "33 rows": (lambda: F.linear(x33.to(D), wd), _product(x33, w)),
        "column-major weight": (lambda: F.linear(x.to(D), column_major.to(D)), _product(x, w)),
        "strided row": (lambda: F.linear(spread.to(D)[:, ::2], wd), _product(spread[:, ::2], w)),
        "one row in each of two batches": (
            lambda: torch.bmm(x3.to(D), w3.to(D).mT),
            (x3.float() @ w3.float().mT).to(dtype),
        ),
        "k above the GEMV limit": (
            lambda: F.linear(wide_x.to(D), wide_w.to(D)),
            _product(wide_x, wide_w),
        ),
    }
    for name, (run, wanted) in cases.items():
        actual, kernel = _kernels(context, run)
        assert kernel == "WMMA_MATMUL", name
        # k = 8193 sums reach about 90 in magnitude: allow a few BF16 steps there.
        atol = 0.5 if name == "k above the GEMV limit" else _ATOL
        torch.testing.assert_close(actual.cpu(), wanted, rtol=_RTOL, atol=atol, msg=name)
