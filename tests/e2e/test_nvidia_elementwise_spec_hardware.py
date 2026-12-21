r"""The elementwise-spec families on the RTX 4090: matmul to batch norm, and a small CNN.

Each family runs once at a small and once at a realistic shape through ``NvMemoryContext``'s own
method (the registered context's), on tensors PyTorch allocated on the card; every output value
is read back and compared with ``tests/fakes/elementwise_reference``'s CPU PyTorch answer (in
float64) for the same inputs; each check prints ``name: N of M outside tolerance (how it is
compared); seconds``. The bodies run on whatever context is registered:
``tests/unit/pytorch/test_nv_device.py`` runs them on ``NvMemoryContext`` over a stand-in card off
the card, which says what is called and with what bytes, nothing about the card's numbers.

How each check compares, and why (a tolerance relative to the result is used nowhere a result can
cancel: float32 summation errs in proportion to the sum of the terms' sizes, not the result's):

=========================================  ======================================================
check                                      comparison
=========================================  ======================================================
relu, threshold_backward, scalar_mul,      exact. Inputs are multiples of 1/4 in [-4, 4) (the
sum, matmul, row_add, column_sum, conv2d,  "grid"): every product and partial sum at the tested
conv2d_backward_input and _weight,         shapes is a float32 exactly, whatever the order of the
max_pool, max_pool_with_indices (values    additions or an FMA (the largest: SUM over 1,000,000,
and indices), max_pool_backward,           under 2**22 on a 1/4 grid; conv2d_backward_weight's
avg_pool (planes of a power-of-two size),  8,192 products, under 2**18 on a 1/16 grid), and
channel_affine, plane_broadcast            avg_pool divides an exact sum by a power of two. This
                                           catches a wrong index, stride, padding or formula.
batch_norm_stats on the grid               exact: each channel is c + v and c - v for grid c and
                                           v (so the mean is c, the deviations +-v, their squares
                                           on a 1/16 grid) over a power-of-two count.
batch_norm_backward_reduce on the grid     exact: grid x and dy, the preset mean a multiple of
                                           1/4 and the preset inverse std 2 (a power of two).
batch_norm_stats, _backward_reduce and     a bound derived from the inputs, per value (below).
batch_norm on normal inputs                Errors of about the bound's size, on data that is not
                                           special; the grid cases carry the formula.
rsqrt (positive normal inputs)             rtol 1e-5, atol 1e-6 (test_batch_norm.py's): one
                                           value each, a square root and a division, no sum.
the CNN's losses, parameters, x.grad       rtol 1e-4, atol 1e-5 (test_cnn_training.py's), not
                                           derived: three steps of a whole network.
_ConvOnCard against F.conv2d's autograd    exact, on the grid: output, x.grad and weight.grad.
=========================================  ======================================================

The derived bounds, with ``eps`` float32's machine epsilon (2**-23, twice the unit roundoff u):
a sum of n float32 terms added in any order errs by at most (n - 1) u sum|terms| (Higham, recursive
summation), and each product, subtraction, division or square root before it adds at most u of
its own size. For each value the bound is ``n * eps * sum|terms|`` (sum: the terms; mean: the
values over n; variance: the squared deviations over n, plus the mean's bound squared; the
backward reduction's dot: |dy (x - mean)| times the inverse std), which covers those n + 3 roundings
for n >= 3. Batch norm (running statistics) is ``8 * eps * (|t| + |bias|)``, t the scaled,
normalised value before the bias is added: the subtraction, the product, the variance's add (half
an ulp through the square root), the square root and the division put at most 4.5 u on t, and the
final add, which can cancel, u on |t| + |bias|: 5.5 u, under 3 eps, so the bound has about 2.9
times to spare.
These bounds are loose by design (worst-case, not typical): at 8,192 terms n * eps is about 1e-3
of sum|terms|, so at the realistic shape they let through an error of about 5 on the backward
reduction's dot, 6 on its sum of dy and 8e-4 on the mean, where float32 errs by about 1e-3 in
practice. So the normal-data case alone catches only errors of about that size or larger: it
passes a dropped term, ``x`` for ``x - mean``, a missing inverse std, some swaps of neighbouring
channels and n - 1 for n. The grid case of the same operation catches every one of those exactly:
it carries the formula. (At the small shape, 128 terms, the bounds are about 64 times tighter.)
The running-statistics batch norm's bound is tight, about 1e-6 relative. Each prints the worst
|error| as a fraction of its bound. In every comparison a NaN or an infinity from the card counts
as outside, and a reference or bound that is not finite fails the test as broken.

The small CNN: conv (3 to 8, 3 x 3, padding 1), batch norm (training), ReLU, 2 x 2 max pooling,
conv (8 to 8, 3 x 3, padding 1), ReLU, linear, mean squared error; three plain SGD steps at
learning rate 0.02 (the loss falls on the CPU at it: 1.335, 1.030, 0.778), written out on both
sides, on the card and on the CPU from one seed, the input requiring its gradient. Checked: each
loss, ``x.grad`` each step, every parameter and running statistic after, and that the loss falls at
every step on both sides. ``nn.Conv2d`` on the card goes through ``run_amd_im2col``, which the
RTX 4090 does not run yet, so both convolutions are a ``torch.autograd.Function`` whose forward is
``run_amd_conv2d`` and whose backward is the two ``CONV2D_BACKWARD_*`` spec operations; the second
conv's input gradient flows into the first, and the first's into ``x.grad``. Of this task's
kernels the CNN runs CONV2D, CONV2D_BACKWARD_INPUT and _WEIGHT, RELU, THRESHOLD_BACKWARD,
MAX_POOL_WITH_INDICES, MAX_POOL_BACKWARD and SCALAR_MUL (``mse_loss``'s gradient). It does not run
the batch-norm kernels (BATCH_NORM, BATCH_NORM_STATS, BATCH_NORM_BACKWARD_REDUCE, CHANNEL_AFFINE,
PLANE_BROADCAST): PyTorch's batch norm on the card is generic, reduce and elementwise ADD and MUL
(``test_nv_device.py`` traces it); those kernels are checked by the family checks above.

Times: each check launches twice into the same shape and prints the second call's time, from a
synchronize to the synchronize after it (one launch, one flush), with the first call's (which also
builds the kernel: nvcc or the disk cache, then the load) in its name; the largest case of each
family is printed for comparison with the 1 s flush wait. SUM over 1,000,000 values (one thread
adds them all) is the last check: if it ever missed the wait it would leave the context refusing
every call, and nothing after it would run.

Skipped with no dock, or with any card but the RTX 4090 in it. After the close, the card is
checked reset. Run alone:

    CHESTNUT_RUN_HARDWARE_TESTS=1 uv run --no-sync pytest -n 0 -m hardware -s \
        tests/e2e/test_nvidia_elementwise_spec_hardware.py
"""

from typing import Any

import pytest
import torch
import torch.nn.functional as F  # noqa: N812 - PyTorch's own name for it
from typing_extensions import override

import chestnut_py
from chestnut_runtime.amd_vector import AmdConvSpec, AmdElementwiseOperation, AmdMatmulSpec
from tests.e2e.nv_comparisons import Compare, bounded, exact, not_falling, relative
from tests.e2e.test_nvidia_sample_hardware import Check, _passes, _report, _timed, card
from tests.fakes import elementwise_reference

pytestmark = pytest.mark.hardware

D = "chestnut"
Op = AmdElementwiseOperation
EPS = torch.finfo(torch.float32).eps  # 2**-23
NORM = (1e-5, 1e-6)  # tests/e2e/hardware/test_batch_norm.py's
TRAINED = (1e-4, 1e-5)  # tests/e2e/hardware/test_cnn_training.py's
LEARNING_RATE = 0.02
_SPEC_METHODS = {
    Op.MATMUL: "run_amd_matmul",
    Op.ROW_ADD: "run_amd_row_add",
    Op.COLUMN_SUM: "run_amd_column_sum",
    Op.CONV2D: "run_amd_conv2d",
    Op.MAX_POOL: "run_amd_max_pool",
    Op.MAX_POOL_WITH_INDICES: "run_amd_max_pool_with_indices",
    Op.AVG_POOL: "run_amd_avg_pool",
    Op.BATCH_NORM: "run_amd_batch_norm",
}


def _context() -> Any:  # noqa: ANN401 - the registered context, NvMemoryContext on the card
    context = chestnut_py.current_context()
    assert context is not None, "no context is registered"
    return context


def _grid(count: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-16, 16, (count,), generator=generator).float() / 4


def _normal(count: int, seed: int) -> torch.Tensor:
    return torch.randn(count, generator=torch.Generator().manual_seed(seed))


def _launch(  # noqa: PLR0913, PLR0917 - one call of a family, as the context takes it
    operation: AmdElementwiseOperation,
    spec: AmdMatmulSpec | AmdConvSpec | None,
    alpha: float,
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Call the family's method for ``operation`` on device tensors ``a``, ``b`` and ``out``."""
    context = _context()
    va = [t.data_ptr() for t in (a, b, out)]
    if spec is None:
        unary = operation in {Op.RELU, Op.SUM, Op.RSQRT}
        count = a.numel()
        context.run_amd_elementwise(operation, va[0], None if unary else va[1], va[2], count, alpha)
        return
    method = _SPEC_METHODS.get(operation)
    if method is None:
        unary = operation in {Op.BATCH_NORM_STATS, Op.PLANE_BROADCAST}
        second = None if unary else va[1]
        context.run_amd_spec_operation(operation, va[0], second, va[2], spec, alpha)
        return
    arguments = {
        "run_amd_matmul": (va[0], va[1], va[2], spec),
        "run_amd_row_add": (va[0], va[1], va[2], spec, alpha),
        "run_amd_column_sum": (va[0], va[2], spec),
        "run_amd_conv2d": (va[0], va[1], va[2], spec),
        "run_amd_max_pool": (va[0], va[2], spec),
        "run_amd_max_pool_with_indices": (va[0], va[2], va[1], spec),
        "run_amd_avg_pool": (va[0], va[2], spec),
        "run_amd_batch_norm": (va[0], va[1], va[2], spec, alpha),
    }[method]
    getattr(context, method)(*arguments)


def family_check(  # noqa: PLR0913 - one family, one shape
    name: str,
    operation: AmdElementwiseOperation,
    spec: AmdMatmulSpec | AmdConvSpec | None,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    alpha: float = 1.0,
    compare: Compare = exact,
    before: torch.Tensor,
) -> Check:
    """Run one family on the card twice; compare every value with CPU PyTorch's answer.

    ``before`` is the output's contents before the launch (BATCH_NORM_BACKWARD_REDUCE reads it).
    The first call (which builds the kernel) writes a copy of it; the second, timed alone, the
    output checked.
    """
    on_a, on_b, warm, on_out = a.to(D), b.to(D), before.to(D), before.to(D)
    _, first = _timed(lambda: _launch(operation, spec, alpha, on_a, on_b, warm))
    _, seconds = _timed(lambda: _launch(operation, spec, alpha, on_a, on_b, on_out))
    want = elementwise_reference.expected(operation, spec, alpha, a, b, before)
    outside, how = compare(on_out.cpu(), want.values)
    total = before.numel()
    if want.indices is not None:
        indices = on_b.cpu().view(torch.int64)[:total]
        outside += exact(indices, want.indices)[0]
        total *= 2
        how += "; indices exact"
    return _report(Check(f"{name} (first call {first:.3f} s)", outside, total, how, seconds))


# -- the families, small and realistic ------------------------------------------------------
def _count(operation: AmdElementwiseOperation, spec: AmdMatmulSpec | AmdConvSpec) -> int:
    from chestnut_runtime.amd_vector import _implied_element_count  # noqa: PLC0415

    return _implied_element_count(operation, spec)


def _spec_check(
    name: str,
    operation: AmdElementwiseOperation,
    spec: AmdMatmulSpec | AmdConvSpec,
    seed: int,
    *,
    alpha: float = 1.0,
) -> Check:
    """Check one family on grid inputs, exactly."""
    count = _count(operation, spec)
    a_count, b_count = elementwise_reference.input_counts(operation, spec, count)
    a, b = _grid(a_count, seed), _grid(b_count or 1, seed + 1)
    if operation is Op.MAX_POOL_BACKWARD:
        assert isinstance(spec, AmdConvSpec)
        b = _pool_indices(spec, seed + 2).view(torch.float32)
    if operation is Op.MAX_POOL_WITH_INDICES:
        b = torch.zeros(2 * count)
    before = torch.full((count,), 3.0)
    return family_check(name, operation, spec, a, b, alpha=alpha, before=before)


def _pool_indices(spec: AmdConvSpec, seed: int) -> torch.Tensor:
    x = _grid(spec.input_element_count, seed).view(
        spec.batch, spec.in_channels, spec.input_height, spec.input_width
    )
    kernel = (spec.kernel_height, spec.kernel_width)
    stride, padding = (spec.stride_height, spec.stride_width), (spec.pad_height, spec.pad_width)
    _, indices = F.max_pool2d(x, kernel, stride, padding, return_indices=True)
    return indices.flatten()


# -- batch norm: grid cases (exact) and normal cases (derived bounds) -------------------------
def _channels(spec: AmdConvSpec, flat: torch.Tensor) -> torch.Tensor:
    """View a flat NCHW tensor as (channel, batch x plane), the order each channel is added in."""
    planes = flat.view(spec.batch, spec.in_channels, -1)
    return planes.transpose(0, 1).reshape(spec.in_channels, -1)


def _paired_grid(spec: AmdConvSpec, seed: int) -> torch.Tensor:
    """Grid values, each channel c + v and c - v: its mean exactly c, its deviations +-v."""
    per_channel = spec.batch * spec.input_height * spec.input_width
    assert per_channel % 2 == 0
    centre = _grid(spec.in_channels, seed).view(-1, 1)
    half = _grid(spec.in_channels * per_channel // 2, seed + 1).view(spec.in_channels, -1)
    values = centre + torch.cat((half, -half), dim=1)
    order = torch.randperm(per_channel, generator=torch.Generator().manual_seed(seed + 2))
    by_channel = values[:, order].view(spec.in_channels, spec.batch, -1)
    return by_channel.transpose(0, 1).flatten()


def _stats_bound(spec: AmdConvSpec, x: torch.Tensor) -> torch.Tensor:
    """BATCH_NORM_STATS's bound per value: [mean | variance] (see the top)."""
    values = _channels(spec, x).double()
    n = values.size(1)
    mean_bound = n * EPS * values.abs().sum(1) / n
    deviations = (values - values.mean(1, keepdim=True)) ** 2
    variance_bound = n * EPS * deviations.sum(1) / n + mean_bound**2
    return torch.cat((mean_bound, variance_bound))


def _reduce_bound(
    spec: AmdConvSpec, dy: torch.Tensor, x: torch.Tensor, before: torch.Tensor
) -> torch.Tensor:
    """BATCH_NORM_BACKWARD_REDUCE's bound per value: [sum(dy) | dot * inverse std]."""
    grads, values = _channels(spec, dy).double(), _channels(spec, x).double()
    n = grads.size(1)
    mean, inverse_std = before.view(2, -1).double()
    dot_terms = (grads * (values - mean.view(-1, 1))).abs().sum(1)
    return torch.cat((n * EPS * grads.abs().sum(1), n * EPS * dot_terms * inverse_std.abs()))


def _norm_bound(spec: AmdConvSpec, x: torch.Tensor, packed: torch.Tensor, epsilon: float) -> Any:  # noqa: ANN401
    """BATCH_NORM's (running statistics) bound per value: 8 eps (|t| + |bias|)."""
    weight, bias, mean, var = packed.view(4, -1).double().view(4, 1, -1, 1)
    planes = x.view(spec.batch, spec.in_channels, -1).double()
    scaled = weight * (planes - mean) / (var + epsilon).sqrt()
    return (8 * EPS * (scaled.abs() + bias.abs())).flatten()


def batch_norm_checks(spec: AmdConvSpec, size: str) -> list[Check]:
    """Check the batch-norm operations on the grid (exactly) and on normal inputs (bounded)."""
    channels, count = spec.in_channels, spec.input_element_count
    pair = 2 * channels
    found = []
    # Statistics: exact on paired grid values, bounded on normal ones.
    x = _paired_grid(spec, 30)
    name = f"batch_norm_stats {size} grid"
    found.append(family_check(name, Op.BATCH_NORM_STATS, spec, x, x[:0], before=torch.zeros(pair)))
    x = _normal(count, 31)
    found.append(
        family_check(
            f"batch_norm_stats {size} normal", Op.BATCH_NORM_STATS, spec, x, x[:0],
            compare=bounded(_stats_bound(spec, x)), before=torch.zeros(pair),
        )
    )  # fmt: skip
    # Backward reduction: preset [mean | inverse std]. Grid: a 1/4-grid mean, inverse std 2.
    dy, x = _grid(count, 32), _grid(count, 33)
    before = torch.cat((_grid(channels, 34), torch.full((channels,), 2.0)))
    found.append(
        family_check(
            f"batch_norm_backward_reduce {size} grid", Op.BATCH_NORM_BACKWARD_REDUCE, spec, dy,
            x, before=before,
        )
    )  # fmt: skip
    # Normal: the mean and inverse std of x itself, as a training step presets them.
    dy, x = _normal(count, 35), _normal(count, 36)
    var, mean = torch.var_mean(_channels(spec, x).double(), 1, correction=0)
    before = torch.cat((mean, (var + 1e-5).rsqrt())).float()
    found.append(
        family_check(
            f"batch_norm_backward_reduce {size} normal", Op.BATCH_NORM_BACKWARD_REDUCE, spec,
            dy, x, compare=bounded(_reduce_bound(spec, dy, x, before)), before=before,
        )
    )  # fmt: skip
    # Running statistics: normal inputs, a positive variance.
    x, packed = _normal(count, 37), _normal(4 * channels, 38)
    packed.view(4, -1)[3].abs_().add_(0.25)
    found.append(
        family_check(
            f"batch_norm {size} {spec}", Op.BATCH_NORM, spec, x, packed, alpha=1e-5,
            compare=bounded(_norm_bound(spec, x, packed, 1e-5)), before=torch.zeros(count),
        )
    )  # fmt: skip
    return found


SMALL_MATMUL = AmdMatmulSpec(2, 3, 4, 5, 1, 1, 4)
BIG_MATMUL = AmdMatmulSpec(256, 256, 256, 256, 1, 256, 1)
SMALL_ROWS = AmdMatmulSpec(3, 4, 2, 4, 1, 1, 4)
BIG_ROWS = AmdMatmulSpec(256, 256, 256, 256, 1, 1, 256)
SMALL_CONV = AmdConvSpec(2, 3, 4, 8, 7, 3, 3, 2, 2, 1, 1)
BIG_CONV = AmdConvSpec(8, 3, 16, 32, 32, 3, 3, 1, 1, 1, 1)
SMALL_POOL = AmdConvSpec(2, 3, 3, 8, 7, 3, 3, 2, 2, 1, 1)
BIG_POOL = AmdConvSpec(8, 16, 16, 32, 32, 2, 2, 2, 2, 0, 0)
SMALL_PLANE = AmdConvSpec(2, 3, 3, 4, 4, 4, 4, 1, 1, 0, 0)  # a 16-value plane: an exact mean
BIG_PLANE = AmdConvSpec(8, 16, 16, 32, 32, 32, 32, 1, 1, 0, 0)
SMALL_NORM = AmdConvSpec(4, 3, 3, 4, 8, 1, 1, 1, 1, 0, 0)  # 128 values a channel
BIG_NORM = AmdConvSpec(8, 16, 16, 32, 32, 1, 1, 1, 1, 0, 0)  # 8,192 values a channel
SMALL_COUNT, BIG_COUNT = 1000, 1_000_000


def elementwise_checks(count: int) -> list[Check]:
    """Check the FP32 operations ``run_amd_elementwise`` gained, on ``count`` elements; SUM last."""
    a, b = _grid(count, 1), _grid(count, 2)
    positive = _normal(count, 3).abs() + 0.25
    three = torch.full((count,), 3.0)
    return [
        family_check(f"relu {count}", Op.RELU, None, a, b[:0], before=three),
        family_check(
            f"threshold_backward {count}", Op.THRESHOLD_BACKWARD, None, a, b, before=three
        ),
        family_check(f"scalar_mul {count}", Op.SCALAR_MUL, None, a, b[:1], before=three),
        family_check(
            f"rsqrt {count}", Op.RSQRT, None, positive, b[:0], compare=relative(*NORM),
            before=three,
        ),
        family_check(f"sum {count}", Op.SUM, None, a, b[:0], before=torch.full((1,), 3.0)),
    ]  # fmt: skip


def spec_checks(*, realistic: bool) -> list[Check]:
    """Every elementwise-spec family once, at the small or the realistic shape."""
    matmul = BIG_MATMUL if realistic else SMALL_MATMUL
    rows = BIG_ROWS if realistic else SMALL_ROWS
    conv = BIG_CONV if realistic else SMALL_CONV
    pool = BIG_POOL if realistic else SMALL_POOL
    plane = BIG_PLANE if realistic else SMALL_PLANE
    norm = BIG_NORM if realistic else SMALL_NORM
    size = "realistic" if realistic else "small"
    return [
        _spec_check(f"matmul {size} {matmul}", Op.MATMUL, matmul, 10),
        _spec_check(f"row_add {size} {rows}", Op.ROW_ADD, rows, 11, alpha=-0.5),
        _spec_check(f"column_sum {size} {rows}", Op.COLUMN_SUM, rows, 12),
        _spec_check(f"conv2d {size} {conv}", Op.CONV2D, conv, 13),
        _spec_check(f"conv2d_backward_input {size}", Op.CONV2D_BACKWARD_INPUT, conv, 14),
        _spec_check(f"conv2d_backward_weight {size}", Op.CONV2D_BACKWARD_WEIGHT, conv, 15),
        _spec_check(f"max_pool {size} {pool}", Op.MAX_POOL, pool, 16),
        _spec_check(f"max_pool_with_indices {size}", Op.MAX_POOL_WITH_INDICES, pool, 17),
        _spec_check(f"max_pool_backward {size}", Op.MAX_POOL_BACKWARD, pool, 18),
        _spec_check(f"avg_pool {size} {plane}", Op.AVG_POOL, plane, 19),
        _spec_check(f"channel_affine {size}", Op.CHANNEL_AFFINE, norm, 23),
        _spec_check(f"plane_broadcast {size}", Op.PLANE_BROADCAST, norm, 24, alpha=0.25),
        *batch_norm_checks(norm, size),
    ]


# -- a small CNN, three SGD steps ------------------------------------------------------------
class _ConvOnCard(torch.autograd.Function):
    """Conv2d by ``run_amd_conv2d``, its gradients by the two ``CONV2D_BACKWARD_*`` operations."""

    @staticmethod
    @override
    def forward(ctx: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        del kwargs
        x, weight, spec = args[0].contiguous(), args[1].contiguous(), args[2]
        ctx.save_for_backward(x, weight)
        ctx.spec = spec
        shape = (spec.batch, spec.out_channels, spec.output_height, spec.output_width)
        out = torch.empty(shape, device=x.device)
        _context().run_amd_conv2d(x.data_ptr(), weight.data_ptr(), out.data_ptr(), spec)
        return out

    @staticmethod
    @override
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, torch.Tensor, None]:
        x, weight = ctx.saved_tensors
        grad = grad_outputs[0].contiguous()
        dx, dw = torch.empty_like(x), torch.empty_like(weight)
        context, spec = _context(), ctx.spec
        context.run_amd_spec_operation(
            Op.CONV2D_BACKWARD_INPUT, grad.data_ptr(), weight.data_ptr(), dx.data_ptr(), spec
        )
        context.run_amd_spec_operation(
            Op.CONV2D_BACKWARD_WEIGHT, grad.data_ptr(), x.data_ptr(), dw.data_ptr(), spec
        )
        return dx, dw, None


def _conv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Convolve 3 x 3 with padding 1: ``_ConvOnCard`` on the card, ``F.conv2d`` on the CPU."""
    if x.device.type != D:
        return F.conv2d(x, weight, padding=1)
    n, c, h, w = x.shape
    spec = AmdConvSpec(n, c, weight.size(0), h, w, 3, 3, 1, 1, 1, 1)
    result = _ConvOnCard.apply(x, weight, spec)
    assert isinstance(result, torch.Tensor)
    return result


def conv_function_check() -> list[Check]:
    """``_ConvOnCard``'s output and both gradients against ``F.conv2d``'s autograd, exactly."""
    x = _grid(8 * 3 * 16 * 16, 40).view(8, 3, 16, 16)
    weight = _grid(8 * 3 * 3 * 3, 41).view(8, 3, 3, 3)
    upstream = _grid(8 * 8 * 16 * 16, 42).view(8, 8, 16, 16)
    cpu = [t.double().requires_grad_() for t in (x, weight)]
    expected = F.conv2d(cpu[0], cpu[1], padding=1)
    expected.backward(upstream.double())
    card_x, card_w = (t.to(D).requires_grad_() for t in (x, weight))
    got, seconds = _timed(lambda: _conv(card_x, card_w))
    got.backward(upstream.to(D))
    pairs: list[tuple[str, torch.Tensor, torch.Tensor]] = [
        ("output", got.detach(), expected.detach())
    ]
    for name, mine, theirs in (("x.grad", card_x, cpu[0]), ("weight.grad", card_w, cpu[1])):
        assert mine.grad is not None
        assert theirs.grad is not None
        pairs.append((name, mine.grad, theirs.grad))
    found = []
    for name, mine, theirs in pairs:
        outside, how = exact(mine.cpu(), theirs.float())
        check = Check(f"_ConvOnCard {name} against F.conv2d", outside, theirs.numel(), how, seconds)
        found.append(_report(check))
    return found


def _cnn_parameters() -> dict[str, torch.Tensor]:
    """Return the CNN's parameters and batch norm's running statistics, seeded, on the CPU."""
    generator = torch.Generator().manual_seed(20261220)
    return {
        "conv1": torch.randn(8, 3, 3, 3, generator=generator) * 0.2,
        "norm_weight": 1.0 + 0.1 * torch.randn(8, generator=generator),
        "norm_bias": 0.1 * torch.randn(8, generator=generator),
        "conv2": torch.randn(8, 8, 3, 3, generator=generator) * 0.1,
        "head_weight": torch.randn(4, 8 * 8 * 8, generator=generator) * 0.05,
        "head_bias": 0.1 * torch.randn(4, generator=generator),
        "running_mean": torch.zeros(8),
        "running_var": torch.ones(8),
    }


_LEARNED = ("conv1", "norm_weight", "norm_bias", "conv2", "head_weight", "head_bias")


def _cnn(state: dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """Conv, batch norm (training), ReLU, 2 x 2 max pool, conv, ReLU, linear (see the top)."""
    y = F.batch_norm(
        _conv(x, state["conv1"]), state["running_mean"], state["running_var"],
        state["norm_weight"], state["norm_bias"], training=True,
    )  # fmt: skip
    y = F.max_pool2d(torch.relu(y), 2)
    y = torch.relu(_conv(y, state["conv2"]))
    return F.linear(y.flatten(1), state["head_weight"], state["head_bias"])


def _sgd_step(
    state: dict[str, torch.Tensor], x: torch.Tensor, target: torch.Tensor
) -> tuple[float, torch.Tensor]:
    """Take one plain SGD step, written out; return the loss and the input's gradient.

    Both sides run this: torch.optim's step asks PyTorch's accelerator whether it is capturing,
    which can open the card for the CPU model's step.
    """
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
    rising = not_falling(losses)
    name = f"cnn loss falls at every step, on the card and on the cpu: {losses}"
    checks.append(_report(Check(name, rising, 2 * (steps - 1), "each below the last", 0.0)))
    outside = total = 0
    for name, theirs in cpu.items():
        outside += compare(on_card[name].detach().cpu(), theirs.detach())[0]
        total += theirs.numel()
    name = f"cnn after {steps} steps: parameters and running statistics"
    checks.append(_report(Check(name, outside, total, compare(x[:0], x[:0])[1], 0.0)))
    return checks


# -- on the card -----------------------------------------------------------------------------
_FAMILIES = (
    "relu", "threshold_backward", "scalar_mul", "rsqrt", "sum", "matmul", "row_add", "column_sum",
    "conv2d", "max_pool", "avg_pool", "batch_norm", "channel_affine", "plane_broadcast",
)  # fmt: skip


def _largest(found: list[Check], family: str) -> None:
    case = max((c for c in found if c.name.startswith(family)), key=lambda c: c.seconds)
    print(f"largest {family}: {case.seconds:.3f} s, second call ({case.name})")  # noqa: T201


@pytest.mark.usefixtures("card")
def test_each_elementwise_spec_family_on_the_rtx_4090_matches_cpu() -> None:
    def checks() -> list[Check]:
        found = elementwise_checks(SMALL_COUNT)
        found += spec_checks(realistic=False) + spec_checks(realistic=True)
        found += elementwise_checks(BIG_COUNT)  # SUM over 1,000,000 last (see the top)
        for family in _FAMILIES:
            _largest(found, family)
        return found

    _passes(checks)


@pytest.mark.usefixtures("card")
def test_a_small_cnn_trains_three_sgd_steps_on_the_rtx_4090_as_on_the_cpu() -> None:
    _passes(lambda: conv_function_check() + cnn_check())


__all__ = [
    "card",
    "cnn_check",
    "conv_function_check",
    "elementwise_checks",
    "spec_checks",
]
