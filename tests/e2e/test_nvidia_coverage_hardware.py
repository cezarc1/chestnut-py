r"""Scan, compaction, ``im2col`` and scatter on the RTX 4090, and a CNN with real convolutions.

Each check runs one operation on the card twice, reads every output value of the second call back
and compares it with a reference computed on the host by CPU PyTorch (in float64 where a float
result is a sum); it prints ``name (first call F s): N of M outside tolerance (how it is
compared); S s``, F the first call's time (which also builds the kernels: nvcc or the disk cache,
then the load) and S the second's, from a synchronize to the synchronize after it. The bodies run
on whatever context is registered: ``tests/unit/pytorch/test_nv_device.py`` runs them (at the small
sizes) on ``NvMemoryContext`` over a stand-in card that computes with the fake card's references,
which says what is called and with what bytes, nothing about the card's numbers.

What each check exercises on the card, and how it compares:

==========================================  ======================================================
check                                       comparison
==========================================  ======================================================
cumsum float32 on the grid: 8 x 125 along   exact. Values are multiples of 1/4 in [-2, 2). Every
the last dimension (one launch, a block a   intermediate the kernel forms (a thread's four, the
row), 64 x 1,500 x 3 along the middle one   block's tree, the spine's tile totals, the Neumaier
(a partial scan, the spine and a            compensations, which stay 0) is the sum of a run of
propagation, strided), 1,000,000 values     the terms, so its size is at most sum|x| <= 2 n:
(977 tiles)                                 2,000,000 < 2**21 at n = 1,000,000. A multiple of 1/4
                                            is a float32 exactly up to 2**22 (24 bits): every
                                            partial sum is exact, in any order, with half the
                                            range to spare. This carries the scan's exactness.
cumsum float32 of normal values, 8 x 125    a bound derived from the inputs, per value:
and 1,000,000                               (k + 1) eps sum_{i<=k} |x_i| for the k-th prefix
                                            (eps = 2**-23 = 2u; any order of k additions errs by
                                            at most k u sum|x|, Higham). Worst case, so loose:
                                            at k = 1,000,000 it lets through about 1e5, where a
                                            dropped tile moves a prefix by about 30. It catches
                                            only gross errors (a NaN, a lost spine level, a sign);
                                            the grid case catches a dropped or doubled tile.
cumsum int64, int32 (to int64) and bool     exact (integers).
(to int64), 8 x 125 and 1,000,000
cumprod float32, 8 x 125 and 1,000,000      exact: +-1 with a 2 at every seventh place and a 0.5
                                            three after it, so the product of any run of them,
                                            which is all the kernel forms, is +-0.5, +-1 or +-2.
cumprod int64, 8 x 125 and 1,000,000        exact: +-1.
nonzero and a boolean mask (masked_select)  exact, shape and values: all false, all true, random
at 1,000 (8 x 125) and 1,000,000, and a     (one in two) and sparse (one in a thousand). The
boolean row index                           count is read back before the compaction, as
                                            chestnut_py does.
im2col's eight operations, called on the    exact for unfold, fold (sums of at most 9 grid
context directly at a small and a           values), the two layouts and the bias. Average
realistic shape: unfold and fold with       pooling's forward pass is one exact sum and one
stride, padding, dilation and groups        division, correctly rounded on the card (nvcc's
(F.unfold itself never reaches the card:    default, no fast math) and in the float64 reference
see below), the convolution layouts with    rounded once to float32 (a quotient double-rounded
a strided bias and a channels-last input,   through float64 is still correctly rounded): exact.
average pooling (padding counted or not,    Adaptive pooling's forward pass is held to one
a divisor override) and adaptive average    rounding, eps |q|: exact on the card by the same
pooling, forward and backward               argument, but the stand-in's reference pools in
                                            float32 PyTorch, an ulp away at places. The
                                            backward passes add up to m = 4 rounded quotients
                                            (windows overlap at most twice a dimension):
                                            bounded by m eps sum|go / divisor|, per value.
F.conv2d, forward and autograd backward      exact on the grid: inputs, weights, bias and the
(x.grad, weight.grad, bias.grad), small      upstream gradient multiples of 1/4 in [-2, 2):
(stride 2, padding 1, dilation 2) and        products are multiples of 1/16 of size <= 4; the
realistic (8 x 16 x 32 x 32, 32 filters      largest sum, weight.grad's over 8 x 32 x 32 = 8,192
3 x 3, padding 1), and F.avg_pool2d and      products, is under 2**15 (2**19 sixteenths < 2**24).
F.adaptive_avg_pool2d through PyTorch        The pools' x.grad: bounded as above.
scatter_, scatter_add_ and scatter_reduce    exact: values +-1, +-2 (and +-0.5 for float32;
(sum, prod, amax, amin, mean; with and       prod: +-1 only), so every sum and product is exact
without self), float32 and int64, 3 rows     and a mean is one division of an exact sum. On
of 40 into 64 and 256 rows of 4,096 into     duplicate indices the card applies a row's updates
4,096, distinct and duplicate indices;       one after another in index order (thread 0 of the
index_add_                                   row's block), so scatter_ keeps the last, as CPU
                                            PyTorch's loop does.
the CNN's losses, x.grad and parameters     rtol 1e-4, atol 1e-5 (test_cnn_training.py's), not
                                            derived: three steps of a whole network.
the CNN's loss falls                        each step below the last, on both sides.
==========================================  ======================================================

In every comparison a NaN or an infinity from the card counts as outside, a reference or a bound
that is not finite fails the test as broken (``tests/e2e/nv_comparisons.py``), and an output of
the wrong shape counts every value outside.

The CNN: conv (3 to 8, 3 x 3, padding 1), batch norm (training), ReLU, 2 x 2 max pooling, conv
(8 to 8, 3 x 3, padding 1, a bias), ReLU, 2 x 2 average pooling, linear, mean squared error; three
plain SGD steps at learning rate 0.05 (the loss falls on the CPU at it: 1.091, 0.981, 0.825),
written out on both sides (``torch.optim`` asks PyTorch's accelerator, which could open the card
for the CPU model), from one seed, the input requiring its gradient. Its convolutions are
``F.conv2d`` on the card: ``run_amd_im2col`` (unfold, the layouts, fold) and the FP32 matmul.

F.unfold and F.fold never reach ``run_amd_im2col``: PyTorch decomposes them into an index with two
index tensors, which chestnut_py refuses on any card (``test_nv_device.py`` traces it). So
the unfold and fold operations are checked by calling the context's ``run_amd_im2col`` directly.

Times: the largest case of each family is printed with its second call's time, for comparison
with the 1 s flush wait. Every flush here is one family's launches (at most three for a scan),
and the largest, at 1,000,000 values (977 blocks of 256 for a scan, 15,625 of 64 for a
compaction), or a scatter's 4,096 serial updates a row, should take milliseconds; the cases at
1,000,000 run last all the same, as a missed wait would leave the context refusing every call
after it.

Skipped with no dock, or with any card but the RTX 4090 in it. After the close, the card is
checked reset. Run alone:

    CHESTNUT_RUN_HARDWARE_TESTS=1 uv run --no-sync pytest -n 0 -m hardware -s \
        tests/e2e/test_nvidia_coverage_hardware.py
"""

import dataclasses
import itertools
import math
from collections.abc import Callable
from typing import Any

import pytest
import torch
import torch.nn.functional as F  # noqa: N812 - PyTorch's own name for it

import chestnut_py
from chestnut_runtime.amd_im2col import (
    AmdConvLayoutSpec,
    AmdIm2ColAnySpec,
    AmdIm2ColOperation,
    AmdIm2ColSpec,
    AmdPool2dSpec,
    avg_pool2d_output_size,
)
from chestnut_runtime.amd_vector import AmdElementwiseDType
from tests.e2e.nv_comparisons import Compare, bounded, exact, not_falling, relative
from tests.e2e.test_nvidia_sample_hardware import Check, _passes, _report, _timed, card

pytestmark = pytest.mark.hardware

D = "chestnut"
EPS = torch.finfo(torch.float32).eps  # 2**-23
TRAINED = (1e-4, 1e-5)  # tests/e2e/hardware/test_cnn_training.py's
LEARNING_RATE = 0.05
LARGE = 1_000_000
Im2Col = AmdIm2ColOperation


def _context() -> Any:  # noqa: ANN401 - the registered context, NvMemoryContext on the card
    context = chestnut_py.current_context()
    assert context is not None, "no context is registered"
    return context


def _grid(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    """Multiples of 1/4 in [-2, 2)."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-8, 8, shape, generator=generator).float() / 4


def _shaped(compare: Compare) -> Compare:
    """``compare``, but an output of the wrong shape (or dtype) counts every value outside."""

    def checked(got: torch.Tensor, want: torch.Tensor) -> tuple[int, str]:
        widened = got.dtype is torch.float32 and want.dtype is torch.float64  # a float64 reference
        if got.shape != want.shape or (got.dtype != want.dtype and not widened):
            return max(want.numel(), 1), f"shape {list(got.shape)} {got.dtype}, wanted those"
        return compare(got, want)

    return checked


def _bounded(bound: torch.Tensor) -> Compare:
    """``bounded``, a zero bound raised to float32's smallest normal (still exact in effect).

    Where every term is 0 the derived bound is 0 and so is the error; without the floor the
    printed worst share would be 0 / 0.
    """
    return bounded(bound.clamp(min=torch.finfo(torch.float32).tiny))


def twice(
    name: str,
    step: Callable[[], torch.Tensor],
    want: torch.Tensor,
    compare: Compare = exact,
) -> Check:
    """Run ``step`` on the card twice; compare the second call's output with ``want``."""
    _, first = _timed(step)
    got, seconds = _timed(step)
    outside, how = _shaped(compare)(got.cpu(), want)
    total = max(want.numel(), 1)
    return _report(Check(f"{name} (first call {first:.3f} s)", outside, total, how, seconds))


# -- scan --------------------------------------------------------------------------------------
def _prefix_bound(x: torch.Tensor, dim: int) -> torch.Tensor:
    """(k + 1) eps sum_{i<=k} |x_i| for each prefix along ``dim`` (see the top)."""
    count = torch.arange(1, x.size(dim) + 1, dtype=torch.float64)
    shape = [1] * x.dim()
    shape[dim] = -1
    return count.view(shape) * EPS * x.double().abs().cumsum(dim)


def _powers_of_two(count: int, seed: int) -> torch.Tensor:
    """+-1, a 2 at every seventh place, a 0.5 three after: a run's product is +-0.5, +-1 or +-2."""
    generator = torch.Generator().manual_seed(seed)
    values = torch.where(torch.randint(0, 2, (count,), generator=generator) == 1, 1.0, -1.0)
    at = torch.arange(count)
    values[at % 7 == 0] *= 2.0
    values[at % 7 == 3] *= 0.5
    return values


def scan_checks(count: int) -> list[Check]:
    """Check cumsum and cumprod on the card against CPU PyTorch, ``count`` values a case."""
    rows = 8 if count < LARGE else 1
    shape = (rows, count // rows)
    found: list[Check] = []
    x = _grid(shape, 1)
    want = x.double().cumsum(1).float()  # exact (see the top)
    found.append(twice(f"cumsum float32 grid {shape}", lambda: x.to(D).cumsum(1), want))
    if count < LARGE:
        strided = _grid((64, 1500, 3), 2)
        found.append(
            twice(
                "cumsum float32 grid (64, 1500, 3) along dim 1",
                lambda: strided.to(D).cumsum(1),
                strided.double().cumsum(1).float(),
            )
        )
    normal = torch.randn(shape, generator=torch.Generator().manual_seed(3))
    found.append(
        twice(
            f"cumsum float32 normal {shape}",
            lambda: normal.to(D).cumsum(1),
            normal.double().cumsum(1),
            _bounded(_prefix_bound(normal, 1)),
        )
    )
    generator = torch.Generator().manual_seed(4)
    for dtype in (torch.int64, torch.int32, torch.bool):
        values = torch.randint(-1000, 1000, shape, generator=generator).to(dtype)
        found.append(
            twice(f"cumsum {dtype} {shape}", lambda v=values: v.to(D).cumsum(1), values.cumsum(1))
        )
    floats = _powers_of_two(math.prod(shape), 5).view(shape)
    found.append(
        twice(f"cumprod float32 {shape}", lambda: floats.to(D).cumprod(1), floats.cumprod(1))
    )
    signs = torch.where(floats > 0, 1, -1).to(torch.int64)
    found.append(twice(f"cumprod int64 {shape}", lambda: signs.to(D).cumprod(1), signs.cumprod(1)))
    return found


# -- compaction --------------------------------------------------------------------------------
def compact_checks(count: int) -> list[Check]:
    """nonzero, masked_select and a boolean row index against CPU PyTorch, all mask kinds."""
    shape = (8, count // 8) if count < LARGE else (count,)
    generator = torch.Generator().manual_seed(6)
    values = _grid(shape, 7)
    masks = {
        "all false": torch.zeros(shape, dtype=torch.bool),
        "all true": torch.ones(shape, dtype=torch.bool),
        "random": torch.randint(0, 2, shape, generator=generator).bool(),
        "sparse": torch.randint(0, 1000, shape, generator=generator) == 0,
    }
    found: list[Check] = []
    on_values = values.to(D)
    for name, mask in masks.items():
        on_mask = mask.to(D)
        found.append(
            twice(
                f"nonzero {name} {shape}", lambda m=on_mask: torch.nonzero(m), torch.nonzero(mask)
            )
        )
        found.append(
            twice(f"masked_select {name} {shape}", lambda m=on_mask: on_values[m], values[mask])
        )
    if count < LARGE:
        rows = torch.tensor([True, False, False, True, True, False, True, False])
        found.append(twice("boolean row index", lambda: on_values[rows.to(D)], values[rows]))
    return found


# -- im2col, on the context --------------------------------------------------------------------
def _strides_last(c: int, h: int, w: int) -> tuple[int, int, int, int]:
    """(N, C, H, W) stored as (N, H, W, C): channels-last."""
    return (h * w * c, 1, w * c, c)


def im2col_specs(*, realistic: bool) -> dict[str, AmdIm2ColAnySpec]:
    """One spec of each operation, every field away from its default; addresses set later."""
    n, c, h, w = (8, 16, 32, 32) if realistic else (2, 4, 7, 6)
    last = _strides_last(c, h, w)
    f = AmdElementwiseDType.FP32
    ph, pw = avg_pool2d_output_size(h, w, 3, 2, 2, 2, 1, 1)
    return {
        "im2col": AmdIm2ColSpec(
            Im2Col.IM2COL, f, 0, 0, n, c, h, w, 3, 2, groups=2, stride_h=2, pad_h=1, pad_w=1,
            dilation_h=2,
        ),
        "im2col channels-last": AmdIm2ColSpec(
            Im2Col.IM2COL, f, 0, 0, n, c, h, w, 2, 3, stride_w=2, pad_w=1, dilation_w=2,
            in_strides=last,
        ),
        "col2im": AmdIm2ColSpec(
            Im2Col.COL2IM, f, 0, 0, n, c, h, w, 3, 2, groups=2, stride_h=2, pad_h=1, pad_w=1,
            dilation_h=2,
        ),
        "gcnl_to_nchw bias": AmdConvLayoutSpec(
            Im2Col.GCNL_TO_NCHW, f, 0, 0, n, c + 2, h - 3, w - 1, groups=2, bias_va=1,
            bias_stride=2,
        ),
        "nchw_to_gcnl channels-last": AmdConvLayoutSpec(
            Im2Col.NCHW_TO_GCNL, f, 0, 0, n, c, h, w, groups=2, in_strides=last
        ),
        "avg_pool2d_forward": AmdPool2dSpec(
            Im2Col.AVG_POOL2D_FORWARD, f, 0, 0, n, c, h, w, ph, pw, 3, 2, 2, 2, 1, 1,
            count_include_pad=False,
        ),
        "avg_pool2d_backward": AmdPool2dSpec(
            Im2Col.AVG_POOL2D_BACKWARD, f, 0, 0, n, c, h, w, ph, pw, 3, 2, 2, 2, 1, 1,
            divisor_override=3,
        ),
        "adaptive_avg_pool2d_forward": AmdPool2dSpec(
            Im2Col.ADAPTIVE_AVG_POOL2D_FORWARD, f, 0, 0, n, c, h, w, (h + 2) // 3, (w + 1) // 2
        ),
        "adaptive_avg_pool2d_backward": AmdPool2dSpec(
            Im2Col.ADAPTIVE_AVG_POOL2D_BACKWARD, f, 0, 0, n, c, h, w, (h + 2) // 3, (w + 1) // 2
        ),
    }  # fmt: skip


def im2col_input_shape(spec: AmdIm2ColAnySpec) -> tuple[int, ...]:
    """Return the logical shape of ``spec``'s input."""
    if isinstance(spec, AmdIm2ColSpec):
        if spec.operation is Im2Col.IM2COL:
            return (spec.batch, spec.channels, spec.in_h, spec.in_w)
        return (spec.col_elements,)
    if isinstance(spec, AmdConvLayoutSpec):
        if spec.operation is Im2Col.GCNL_TO_NCHW:
            return (spec.output_elements,)
        return (spec.batch, spec.channels, spec.out_h, spec.out_w)
    if spec.operation in {Im2Col.AVG_POOL2D_FORWARD, Im2Col.ADAPTIVE_AVG_POOL2D_FORWARD}:
        return (spec.batch, spec.channels, spec.in_h, spec.in_w)
    return (spec.batch, spec.channels, spec.out_h, spec.out_w)


def _pool(spec: AmdPool2dSpec, x: torch.Tensor) -> torch.Tensor:
    if spec.operation in {Im2Col.ADAPTIVE_AVG_POOL2D_FORWARD, Im2Col.ADAPTIVE_AVG_POOL2D_BACKWARD}:
        return F.adaptive_avg_pool2d(x, (spec.out_h, spec.out_w))
    return F.avg_pool2d(
        x, (spec.kernel_h, spec.kernel_w), (spec.stride_h, spec.stride_w),
        (spec.pad_h, spec.pad_w), count_include_pad=spec.count_include_pad,
        divisor_override=spec.divisor_override or None,
    )  # fmt: skip


def im2col_expected(spec: AmdIm2ColAnySpec, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """CPU PyTorch's answer for ``spec`` on input ``x`` (its logical shape), in the AMD layout.

    unfold's columns are (groups, C/groups x kh x kw, N x L), the transpose of ``F.unfold``'s
    (N, C x kh x kw, L) by group; fold reads them; GCNL is (C, N, H, W). A backward pass is the
    autograd of its forward with ``x`` as the output's gradient. In float64 for the pools.
    """
    n = spec.batch
    if isinstance(spec, AmdIm2ColSpec):
        geometry = {
            "kernel_size": (spec.kernel_h, spec.kernel_w),
            "dilation": (spec.dilation_h, spec.dilation_w),
            "padding": (spec.pad_h, spec.pad_w),
            "stride": (spec.stride_h, spec.stride_w),
        }
        oh, ow = spec.output_spatial
        k_col = spec.channels // spec.groups * spec.kernel_h * spec.kernel_w
        if spec.operation is Im2Col.IM2COL:
            unfolded = F.unfold(x, **geometry).view(n, spec.groups, k_col, oh * ow)
            return unfolded.permute(1, 2, 0, 3).flatten()
        columns = x.view(spec.groups, k_col, n, oh * ow).permute(2, 0, 1, 3)
        return F.fold(columns.reshape(n, -1, oh * ow), (spec.in_h, spec.in_w), **geometry).flatten()
    if isinstance(spec, AmdConvLayoutSpec):
        if spec.operation is Im2Col.GCNL_TO_NCHW:
            out = x.view(spec.channels, n, spec.out_h, spec.out_w).transpose(0, 1)
            if spec.bias_va:
                out = out + bias[: spec.channels * spec.bias_stride : spec.bias_stride].view(
                    1, -1, 1, 1
                )
            return out.flatten()
        grouped = x.view(n, spec.groups, spec.channels // spec.groups, spec.out_h * spec.out_w)
        return grouped.permute(1, 2, 0, 3).flatten()
    if spec.operation in {Im2Col.AVG_POOL2D_FORWARD, Im2Col.ADAPTIVE_AVG_POOL2D_FORWARD}:
        return _pool(spec, x.double()).flatten()
    leaf = torch.zeros(n, spec.channels, spec.in_h, spec.in_w, dtype=torch.float64)
    leaf.requires_grad_()
    _pool(spec, leaf).backward(x.double())
    assert leaf.grad is not None
    return leaf.grad.flatten()


def _pool_backward_bound(spec: AmdPool2dSpec, go: torch.Tensor) -> torch.Tensor:
    """Return m eps sum|go / divisor| per value, m = 4 quotients at most (see the top)."""
    return 4 * EPS * im2col_expected(spec, go.abs(), go[:0])


def _on_card(spec: AmdIm2ColAnySpec, source: torch.Tensor, bias: torch.Tensor) -> Any:  # noqa: ANN401
    """Return ``spec`` on device tensors (input stored as its strides say, output, bias)."""
    out = torch.empty(spec.output_elements, device=D)
    moved: dict[str, Any] = {"in_va": source.data_ptr(), "out_va": out.data_ptr()}
    if isinstance(spec, AmdConvLayoutSpec) and spec.bias_va:
        moved["bias_va"] = bias.data_ptr()
    return dataclasses.replace(spec, **moved), out


def im2col_checks(*, realistic: bool) -> list[Check]:
    """Each of the eight operations on the context, once at the small or the realistic shape."""
    size = "realistic" if realistic else "small"
    found: list[Check] = []
    for seed, (name, shape) in enumerate(im2col_specs(realistic=realistic).items()):
        logical = _grid(im2col_input_shape(shape), 100 + seed)
        stored = logical.permute(0, 2, 3, 1) if shape.in_strides is not None else logical
        source = stored.contiguous().to(D)
        bias = _grid((2 * 64,), 200 + seed)
        on_bias = bias.to(D)
        spec, out = _on_card(shape, source, on_bias)
        want = im2col_expected(spec, logical, bias)
        compare: Compare = exact
        if spec.operation in {Im2Col.AVG_POOL2D_BACKWARD, Im2Col.ADAPTIVE_AVG_POOL2D_BACKWARD}:
            assert isinstance(spec, AmdPool2dSpec)
            compare = _bounded(_pool_backward_bound(spec, logical))
        elif spec.operation is Im2Col.ADAPTIVE_AVG_POOL2D_FORWARD:
            compare = _bounded(EPS * want.abs())  # one rounding (see the top)
        else:
            want = want.float()  # exact: the float64 reference is a float32

        def step(spec: AmdIm2ColAnySpec = spec, out: torch.Tensor = out) -> torch.Tensor:
            _context().run_amd_im2col(spec)
            return out

        found.append(twice(f"{name} {size} {im2col_input_shape(spec)}", step, want, compare))
    return found


# -- convolution and pooling through PyTorch ------------------------------------------------
def _autograd(
    step: Callable[..., torch.Tensor], inputs: list[torch.Tensor], upstream: torch.Tensor
) -> list[torch.Tensor]:
    """Return ``step``'s output and each input's gradient for ``upstream``."""
    leaves = [t.detach().requires_grad_() for t in inputs]
    out = step(*leaves)
    out.backward(upstream)
    grads = [leaf.grad for leaf in leaves]
    assert all(g is not None for g in grads)
    return [out.detach(), *[g for g in grads if g is not None]]


def conv_pool_checks(*, realistic: bool) -> list[Check]:
    """F.conv2d, F.avg_pool2d and F.adaptive_avg_pool2d forward and backward against autograd."""
    size = "realistic" if realistic else "small"
    if realistic:
        x, weight, bias = _grid((8, 16, 32, 32), 300), _grid((32, 16, 3, 3), 301), _grid((32,), 302)

        def conv(t: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return F.conv2d(t, w, b, padding=1)
    else:
        x, weight, bias = _grid((2, 4, 9, 8), 300), _grid((6, 4, 3, 3), 301), _grid((6,), 302)

        def conv(t: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return F.conv2d(t, w, b, stride=2, padding=1, dilation=2)

    def avg(t: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(t, 3, 2, 1, count_include_pad=False)

    def adaptive(t: torch.Tensor) -> torch.Tensor:
        return F.adaptive_avg_pool2d(t, (5, 3))

    found: list[Check] = []
    cases: list[tuple[str, Callable[..., torch.Tensor], list[torch.Tensor]]] = [
        ("conv2d", conv, [x, weight, bias]),
        ("avg_pool2d", avg, [x]),
        ("adaptive_avg_pool2d", adaptive, [x]),
    ]
    for name, step, inputs in cases:
        found += _autograd_checks(f"{name} {size}", step, inputs)
    return found


def _autograd_checks(
    name: str, step: Callable[..., torch.Tensor], inputs: list[torch.Tensor]
) -> list[Check]:
    """Check ``step``'s output and each input's gradient on the card against float64 autograd."""
    upstream = _grid(tuple(step(*inputs).shape), 303)
    want = _autograd(step, [t.double() for t in inputs], upstream.double())
    on_inputs = [t.to(D) for t in inputs]
    on_upstream = upstream.to(D)
    labels = ["output", *(["x.grad", "weight.grad", "bias.grad"][: len(inputs)])]
    found: list[Check] = []
    for at, label in enumerate(labels):
        compare: Compare = exact
        if not name.startswith("conv2d") and label == "x.grad":  # summed rounded quotients
            bound = _autograd(step, [inputs[0].double()], upstream.double().abs())[1]
            compare = _bounded(4 * EPS * bound)
        elif name.startswith("adaptive_avg_pool2d"):  # one rounding (see the top)
            compare = _bounded(EPS * want[at].abs())

        def run(at: int = at) -> torch.Tensor:
            return _autograd(step, on_inputs, on_upstream)[at]

        want_at = want[at].float() if compare is exact else want[at]
        found.append(twice(f"{name} {label}", run, want_at, compare))
    return found


# -- scatter -----------------------------------------------------------------------------------
_MODES = ("sum", "prod", "amax", "amin", "mean")


def _scatter_values(dtype: torch.dtype, shape: tuple[int, int], seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    pool = torch.tensor([1.0, -1.0, 2.0, -2.0] + ([0.5, -0.5] if dtype.is_floating_point else []))
    return pool[torch.randint(0, len(pool), shape, generator=generator)].to(dtype)


Scatter = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def _scatter_check(
    name: str, out: torch.Tensor, index: torch.Tensor, src: torch.Tensor, call: Scatter
) -> Check:
    """Run ``call`` (out, index, src) on a copy of ``out`` on the card and on the CPU."""
    on_out, on_index, on_src = out.to(D), index.to(D), src.to(D)
    return twice(
        name, lambda: call(on_out.clone(), on_index, on_src), call(out.clone(), index, src)
    )


def scatter_checks(*, realistic: bool) -> list[Check]:
    """Check scatter_, scatter_add_, each scatter_reduce mode and index_add_ against CPU PyTorch."""
    rows, places, width = (256, 4096, 4096) if realistic else (3, 64, 40)
    size = f"{rows}x{width} into {rows}x{places}"
    found: list[Check] = []
    for duplicates in (False, True):
        generator = torch.Generator().manual_seed(400 + int(duplicates))
        if duplicates:  # about 64 updates of each of 64 places a row; 6 or 7 of 6 at the small size
            index = torch.randint(0, 64 if realistic else 6, (rows, width), generator=generator)
        else:
            index = torch.stack(
                [torch.randperm(places, generator=generator)[:width] for _ in range(rows)]
            )
        kind = "duplicates" if duplicates else "distinct"
        for dtype in (torch.float32, torch.int64):
            out = _scatter_values(dtype, (rows, places), 401)
            src = _scatter_values(dtype, (rows, width), 402)
            signs = torch.where(src > 0, 1, -1).to(dtype)  # prod: +-1 only
            label = f"{kind} {dtype} {size}"
            found.append(
                _scatter_check(
                    f"scatter_ {label}", out, index, src, lambda o, i, s: o.scatter_(1, i, s)
                )
            )
            found.append(
                _scatter_check(
                    f"scatter_add_ {label}", out, index, src,
                    lambda o, i, s: o.scatter_add_(1, i, s),
                )
            )  # fmt: skip
            for mode, include_self in itertools.product(_MODES, (True, False)):

                def reduce(
                    o: torch.Tensor, i: torch.Tensor, s: torch.Tensor,
                    mode: str = mode, include_self: bool = include_self,
                ) -> torch.Tensor:  # fmt: skip
                    return o.scatter_reduce_(1, i, s, mode, include_self=include_self)

                name = f"scatter_reduce {mode} self={include_self} {label}"
                values = signs if mode == "prod" else src
                found.append(_scatter_check(name, out, index, values, reduce))
    target = _grid((places, 64), 403)
    rows_at = torch.randint(0, places, (width,), generator=torch.Generator().manual_seed(404))
    added = _grid((width, 64), 405)
    found.append(
        _scatter_check(
            f"index_add_ {width} rows into {places}", target, rows_at, added,
            lambda o, i, s: o.index_add_(0, i, s),
        )
    )  # fmt: skip
    return found


# -- a small CNN, three SGD steps ------------------------------------------------------------
def _cnn_parameters() -> dict[str, torch.Tensor]:
    """Return the CNN's parameters and batch norm's running statistics, seeded, on the CPU."""
    generator = torch.Generator().manual_seed(20261222)
    return {
        "conv1": torch.randn(8, 3, 3, 3, generator=generator) * 0.2,
        "norm_weight": 1.0 + 0.1 * torch.randn(8, generator=generator),
        "norm_bias": 0.1 * torch.randn(8, generator=generator),
        "conv2": torch.randn(8, 8, 3, 3, generator=generator) * 0.1,
        "conv2_bias": 0.1 * torch.randn(8, generator=generator),
        "head_weight": torch.randn(4, 8 * 4 * 4, generator=generator) * 0.05,
        "head_bias": 0.1 * torch.randn(4, generator=generator),
        "running_mean": torch.zeros(8),
        "running_var": torch.ones(8),
    }


_LEARNED = ("conv1", "norm_weight", "norm_bias", "conv2", "conv2_bias", "head_weight", "head_bias")


def _cnn(state: dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """Conv, batch norm, ReLU, max pool, conv, ReLU, average pool, linear (see the top)."""
    y = F.batch_norm(
        F.conv2d(x, state["conv1"], padding=1), state["running_mean"], state["running_var"],
        state["norm_weight"], state["norm_bias"], training=True,
    )  # fmt: skip
    y = F.max_pool2d(torch.relu(y), 2)
    y = torch.relu(F.conv2d(y, state["conv2"], state["conv2_bias"], padding=1))
    y = F.avg_pool2d(y, 2)
    return F.linear(y.flatten(1), state["head_weight"], state["head_bias"])


def _sgd_step(
    state: dict[str, torch.Tensor], x: torch.Tensor, target: torch.Tensor
) -> tuple[float, torch.Tensor]:
    """Take one plain SGD step, written out; return the loss and the input's gradient."""
    x = x.detach().requires_grad_()
    loss = F.mse_loss(_cnn(state, x), target)
    loss.backward()
    with torch.no_grad():
        for name in _LEARNED:
            learned = state[name]
            grad = learned.grad
            assert grad is not None
            learned.sub_(LEARNING_RATE * grad)
            learned.grad = None
    assert x.grad is not None
    return float(loss.item()), x.grad.cpu()


def cnn_check(steps: int = 3) -> list[Check]:
    """Train the CNN ``steps`` SGD steps on the card and on the CPU from one seed."""
    cpu = _cnn_parameters()
    on_card = {name: value.to(D) for name, value in cpu.items()}
    for state in (cpu, on_card):
        for name in _LEARNED:
            state[name].requires_grad_()
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(8, 3, 16, 16, generator=generator)
    target = torch.randn(8, 4, generator=generator)
    x_card, target_card = x.to(D), target.to(D)
    compare = relative(*TRAINED)
    checks: list[Check] = []
    losses: list[tuple[float, float]] = []
    for step in range(steps):
        expected, expected_grad = _sgd_step(cpu, x, target)
        (got, got_grad), seconds = _timed(lambda: _sgd_step(on_card, x_card, target_card))
        losses.append((got, expected))
        outside, how = compare(torch.tensor([got]), torch.tensor([expected]))
        grad_outside, _ = compare(got_grad, expected_grad)
        name = f"cnn step {step + 1}: loss {got:.6f}, cpu {expected:.6f}; and x.grad"
        total = 1 + expected_grad.numel()
        checks.append(_report(Check(name, outside + grad_outside, total, how, seconds)))
    name = f"cnn loss falls at every step, on the card and on the cpu: {losses}"
    falls = Check(name, not_falling(losses), 2 * (steps - 1), "each below the last", 0.0)
    checks.append(_report(falls))
    outside = total = 0
    for name, theirs in cpu.items():
        outside += compare(on_card[name].detach().cpu(), theirs.detach())[0]
        total += theirs.numel()
    name = f"cnn after {steps} steps: parameters and running statistics"
    checks.append(_report(Check(name, outside, total, compare(x[:0], x[:0])[1], 0.0)))
    return checks


# -- on the card -----------------------------------------------------------------------------
_FAMILIES = ("cumsum ", "cumprod ", "nonzero ", "masked_select ", "im2col ", "col2im ",
             "gcnl_to_nchw ", "nchw_to_gcnl ", "avg_pool2d", "adaptive_avg_pool2d", "conv2d ",
             "scatter_ ", "scatter_add_ ", "scatter_reduce ", "index_add_ ")  # fmt: skip


def _largest(found: list[Check], family: str) -> None:
    case = max((c for c in found if c.name.startswith(family)), key=lambda c: c.seconds)
    print(f"largest {family.strip()}: {case.seconds:.3f} s, second call ({case.name})")  # noqa: T201


def small_checks() -> list[Check]:
    """Every family at its small size (what the stand-in test runs off the card too)."""
    return [
        *scan_checks(1000),
        *compact_checks(1000),
        *im2col_checks(realistic=False),
        *conv_pool_checks(realistic=False),
        *scatter_checks(realistic=False),
    ]


@pytest.mark.usefixtures("card")
def test_scan_compaction_im2col_and_scatter_on_the_rtx_4090_match_cpu() -> None:
    def checks() -> list[Check]:
        found = small_checks()
        found += im2col_checks(realistic=True) + conv_pool_checks(realistic=True)
        found += scatter_checks(realistic=True)
        found += scan_checks(LARGE) + compact_checks(LARGE)  # 1,000,000 values last (see the top)
        for family in _FAMILIES:
            _largest(found, family)
        return found

    _passes(checks)


@pytest.mark.usefixtures("card")
def test_a_small_cnn_with_conv2d_and_average_pooling_trains_on_the_rtx_4090_as_on_the_cpu() -> None:
    _passes(cnn_check)


__all__ = [
    "card",
    "cnn_check",
    "compact_checks",
    "conv_pool_checks",
    "im2col_checks",
    "im2col_expected",
    "im2col_input_shape",
    "im2col_specs",
    "scan_checks",
    "scatter_checks",
    "small_checks",
]
