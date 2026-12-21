import copy
import gc
import json
import zlib
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch
import torch.nn.functional as F  # noqa: N812 - PyTorch's conventional alias
from torch.nn.attention import SDPBackend, sdpa_kernel

from chestnut_py import _generic, register_device
from chestnut_runtime import DEFAULT_STREAM_OPTIONS, MemoryContext

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

D = "chestnut"
_DTYPES = (torch.bfloat16, torch.float16)
_MULTIPLIES = frozenset({"GEMV", "ROWS_MATMUL", "WMMA_MATMUL"})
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


def _launched(context: MemoryContext, run: "Callable[[], object]") -> list[str]:
    """Run ``run``, wait for it, and return the names of the kernels it launched."""
    trace = context.stream_trace()
    before = 0 if trace is None else len(trace.records())
    run()
    context.synchronize()
    trace = context.stream_trace()
    assert trace is not None
    return [record.kernel for record in trace.records()[before:]]


def _kernels(context: MemoryContext, run: "Callable[[], torch.Tensor]") -> tuple[torch.Tensor, str]:
    """Run ``run`` and return its result and the one multiply kernel it launched."""
    results: list[torch.Tensor] = []
    launched = _launched(context, lambda: results.append(run()))
    multiplies = [name for name in launched if name in _MULTIPLIES]
    assert len(multiplies) == 1, launched
    return results[0], multiplies[0]


def _integers(generator: torch.Generator, *shape: int, dtype: torch.dtype) -> torch.Tensor:
    # |x| <= 3: with k <= 2048 every partial sum is an integer below 2**24, so FP32 sums are
    # exact in any order and the one rounding to the output dtype is fully determined.
    return torch.randint(-3, 4, shape, generator=generator).to(dtype)


def _product(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Return ``x @ w.T`` on the CPU with FP32 sums and one rounding."""
    return (x.float() @ w.float().T).to(x.dtype)


def _generator(*key: object) -> torch.Generator:
    return torch.Generator().manual_seed(zlib.crc32(repr(key).encode()))


# Bitwise comparisons go through torch.equal, which counts -0 equal to +0: the kernel's zero
# sums are +0 where the CPU's can be -0 (docs/compatibility.md).


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
@pytest.mark.parametrize("m", [2, 16, 32])
@pytest.mark.parametrize(("n", "k"), _SHAPES, ids=str)
def test_few_row_multiplies_take_the_rows_kernel_and_equal_cpu(
    context: MemoryContext, dtype: torch.dtype, m: int, n: int, k: int
) -> None:
    generator = _generator(m, n, k, dtype)
    w = _integers(generator, n, k, dtype=dtype)
    x = _integers(generator, m, k, dtype=dtype)
    bias = _integers(generator, n, dtype=dtype)
    wd, xd, biasd = w.to(D), x.to(D), bias.to(D)
    expected = _product(x, w)
    cases: dict[str, tuple[Callable[[], torch.Tensor], torch.Tensor]] = {
        "linear": (lambda: F.linear(xd, wd), expected),
        "x @ W.T": (lambda: xd @ wd.T, expected),
        "mm": (lambda: torch.mm(xd, wd.t()), expected),
        # addmm rounds the product, then adds the bias in one more kernel and rounds again.
        "addmm": (
            lambda: torch.addmm(biasd, xd, wd.t()),
            (expected.float() + bias.float()).to(dtype),
        ),
    }
    for name, (run, wanted) in cases.items():
        actual, kernel = _kernels(context, run)
        assert kernel == "ROWS_MATMUL", name
        assert torch.equal(actual.cpu(), wanted), name

    actual, kernel = _kernels(
        context, lambda: _generic.wmma_matmul(xd, wd.T, out_dtype=torch.float32)
    )
    assert kernel == "ROWS_MATMUL"
    assert actual.dtype is torch.float32
    assert torch.equal(actual.cpu(), x.float() @ w.float().T)


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_decoder_linear_on_16_streams_takes_the_rows_kernel_within_fp32_bounds(
    context: MemoryContext, dtype: torch.dtype
) -> None:
    # The decoder's call: torch.nn.Linear on a (1, 16 streams, hidden) activation, with normal
    # values. Reference: the exact sum in FP64. Tolerance: FP32 accumulation of k terms in any
    # order stays within k * 2**-24 * sum |x w| of the exact sum, and the 16-bit output adds
    # half an ulp of its own, at most 2**-8 (BF16) or 2**-11 (FP16) of the value, plus FP16's
    # subnormal spacing.
    m, n, k = 16, 6144, 2048
    generator = _generator(m, n, k, dtype, "linear")
    linear = torch.nn.Linear(k, n, bias=False, dtype=dtype)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(n, k, generator=generator) * 0.05)
    device_linear = copy.deepcopy(linear).to(D)
    x = torch.randn(1, m, k, generator=generator).to(dtype)
    with torch.inference_mode():
        actual, kernel = _kernels(context, lambda: device_linear(x.to(D)))
    assert kernel == "ROWS_MATMUL"
    assert actual.shape == (1, m, n)
    w = linear.weight.detach()
    exact = x[0].double() @ w.double().T
    bound = k * 2.0**-24 * (x[0].double().abs() @ w.double().abs().T)
    half_ulp = 2.0**-8 if dtype is torch.bfloat16 else 2.0**-11
    bound = bound + half_ulp * (exact.abs() + bound) + (2.0**-25 if dtype is torch.float16 else 0)
    error = (actual[0].cpu().double() - exact).abs()
    assert bool((error <= bound).all()), float((error / bound).max())


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_other_layouts_stay_on_wmma_and_equal_cpu(
    context: MemoryContext, dtype: torch.dtype
) -> None:
    m, n, k = 16, 1003, 517
    generator = _generator(m, n, k, dtype, "wmma")
    w = _integers(generator, n, k, dtype=dtype)
    x = _integers(generator, m, k, dtype=dtype)
    v = _integers(generator, k, n, dtype=dtype)
    padded = _integers(generator, n, k + 5, dtype=dtype)
    spread = _integers(generator, m, 2 * k, dtype=dtype)
    x3 = _integers(generator, 2, m, k, dtype=dtype)
    w3 = _integers(generator, 2, n, k, dtype=dtype)
    x33 = _integers(generator, 33, k, dtype=dtype)
    wd, xd = w.to(D), x.to(D)
    cases: dict[str, tuple[Callable[[], torch.Tensor], torch.Tensor]] = {
        # torch.mm(x, V) with a plain [k, n] matrix: column-major from the kernel's side.
        "mm with a [k, n] matrix": (
            lambda: torch.mm(xd, v.to(D)),
            (x.float() @ v.float()).to(dtype),
        ),
        "column-major weight": (
            lambda: F.linear(xd, w.t().contiguous().t().to(D)),
            _product(x, w),
        ),
        "weight rows with padding": (
            lambda: F.linear(xd, padded.to(D)[:, :k]),
            _product(x, padded[:, :k]),
        ),
        "strided activation": (
            lambda: F.linear(spread.to(D)[:, ::2], wd),
            _product(spread[:, ::2], w),
        ),
        "two batches with a weight each": (
            lambda: torch.bmm(x3.to(D), w3.to(D).mT),
            (x3.float() @ w3.float().mT).to(dtype),
        ),
        "33 rows": (lambda: F.linear(x33.to(D), wd), _product(x33, w)),
    }
    for name, (run, wanted) in cases.items():
        actual, kernel = _kernels(context, run)
        assert kernel == "WMMA_MATMUL", name
        assert torch.equal(actual.cpu(), wanted), name


def test_a_captured_routed_linear_replays_on_new_activations(tmp_path: Path) -> None:
    # The decode engine's reference path: F.linear captured in a graph, its activation
    # overwritten in place, the graph replayed. The graph's own record of its launches says
    # which multiply it captured (replays add nothing to the stream trace).
    m, n, k = 16, 2048, 2048
    generator = _generator(m, n, k, "graph")
    w = (torch.randn(n, k, generator=generator) * 0.05).to(torch.bfloat16)
    first = torch.randn(m, k, generator=generator).to(torch.bfloat16)
    second = torch.randn(m, k, generator=generator).to(torch.bfloat16)
    wd, xd = w.to(D), first.to(D)
    dump = tmp_path / "graph.json"
    with torch.inference_mode():
        eager = F.linear(second.to(D), wd).cpu()
        graph = torch.accelerator.Graph()
        graph.enable_debug_mode()
        with graph:
            static = F.linear(xd, wd)
        graph.debug_dump(str(dump))
        xd.copy_(second.to(D))
        graph.replay()
        replayed = static.cpu()
        graph.reset()
        del static
    captured = [launch["kernel"] for launch in json.loads(dump.read_text())["launches"]]
    assert [name for name in captured if name in _MULTIPLIES] == ["ROWS_MATMUL"], captured
    assert torch.equal(replayed, eager)


_SDPA_LENGTH = 16
_SDPA_LABEL = "aten._scaled_dot_product_fused_attention_overrideable"


def test_attention_with_one_head_runs_its_score_products_on_the_rows_kernel(
    context: MemoryContext,
) -> None:
    # Batch = heads = 1 and 16 query rows: Q @ K^T (forward, and again in the backward) and
    # dO @ V^T (backward) hand wmma_matmul a contiguous [1, 16, E] left operand and the
    # transposed view of a contiguous [1, S, E] matrix, so they take the rows kernel; P @ V,
    # P^T @ dO, dS @ K and dS^T @ Q keep WMMA. Reference: CPU math attention in FP32, rounded
    # to BF16. Tolerance: rtol 1.6e-2, atol 1e-2, the one test_wmma_matmul.py's
    # test_bf16_sdpa_matches_cpu_and_gpu_time holds the overrideable path to against the same
    # reference at nanoGPT's laptop size. The overrideable path rounds P and scale * dS to
    # BF16 where math keeps FP32, and that rounding, not the order of the FP32 sums, is what
    # the tolerance covers; rows of 16 keys accumulate fewer such roundings than rows of 64.
    length, size = _SDPA_LENGTH, 64
    generator = _generator(length, size, "sdpa")
    sources = [
        torch.randn(1, 1, length, size, generator=generator).to(torch.bfloat16) for _ in "qkv"
    ]
    grad = torch.randn(1, 1, length, size, generator=generator).to(torch.bfloat16)
    q, k, v = (source.float().requires_grad_() for source in sources)
    with sdpa_kernel(SDPBackend.MATH):
        math_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    math_out.backward(grad.float())
    expected = [math_out.detach()]
    for leaf in (q, k, v):
        assert leaf.grad is not None
        expected.append(leaf.grad)

    qd, kd, vd = (source.to(D).requires_grad_() for source in sources)
    device_grad = grad.to(D)
    context.synchronize()
    trace = context.stream_trace()
    start = 0 if trace is None else len(trace.records())
    out = F.scaled_dot_product_attention(qd, kd, vd, is_causal=True)
    context.synchronize()
    trace = context.stream_trace()
    assert trace is not None
    middle = len(trace.records())
    out.backward(device_grad)
    context.synchronize()
    records = trace.records()[start:]
    assert any(record.label == _SDPA_LABEL for record in records), "not the overrideable path"
    forward = [r.kernel for r in records[: middle - start] if r.kernel in _MULTIPLIES]
    backward = [r.kernel for r in records[middle - start :] if r.kernel in _MULTIPLIES]
    assert forward == ["ROWS_MATMUL", "WMMA_MATMUL"]  # S = Q @ K^T, O = P @ V
    assert backward == [
        "ROWS_MATMUL",  # S = Q @ K^T again
        "WMMA_MATMUL",  # dV = P^T @ dO
        "ROWS_MATMUL",  # dP = dO @ V^T
        "WMMA_MATMUL",  # dQ = dS @ K
        "WMMA_MATMUL",  # dK = dS^T @ Q
    ]
    actual = [out.detach().cpu()]
    for leaf in (qd, kd, vd):
        assert leaf.grad is not None
        actual.append(leaf.grad.cpu())
    for name, got, wanted in zip(("out", "dq", "dk", "dv"), actual, expected, strict=True):
        assert got.dtype is torch.bfloat16, name
        torch.testing.assert_close(got, wanted.to(torch.bfloat16), rtol=1.6e-2, atol=1e-2, msg=name)
