"""CPU PyTorch's answer for each FP32 operation of ``amd_vector``'s elementwise kernel.

``expected`` takes one operation, its spec, its alpha and its inputs as flat float32 tensors and
returns what the kernel must write: the output, and for ``MAX_POOL_WITH_INDICES`` the int64
indices it writes through ``input_b``. Each answer is ``torch.nn.functional`` (``conv2d``,
``max_pool2d``, ``batch_norm``, and autograd through ``conv2d`` for its gradients) or a plain tensor
expression, never a transcription of the kernel's loops; ``run`` applies it to memory read and
written through two callables, as a stand-in card or ``FakeMemoryContext`` holds it.

Where the operation's meaning is not a PyTorch function's, it is taken from the kernel text, and
said here:

* ``AVG_POOL`` is a global average: every output position of a plane is the mean of the whole
  input plane; the spec's kernel, stride and padding set only the output's height and width.
* ``MAX_POOL``, ``AVG_POOL``, ``MAX_POOL_WITH_INDICES`` and ``BATCH_NORM`` read channel ``c`` of
  the input for channel ``c`` of the output: with fewer output than input channels they give the
  first channels' answer (``chestnut_py``'s ``max_pool_spec`` always passes equal counts).
  ``BATCH_NORM`` also reads input position ``p`` for output position ``p``: an output plane
  smaller than the input's gives its top-left corner.
* ``BATCH_NORM_BACKWARD_REDUCE`` reads ``[mean | inverse std]`` from its output before it writes
  ``[sum(dy) | sum(dy * (x - mean)) * inverse std]`` there.
* ``SUM`` writes one value, the sum of every input.
"""

import struct
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812 - PyTorch's own name for it

from chestnut_runtime.amd_vector import AmdConvSpec, AmdElementwiseOperation, AmdMatmulSpec

Op = AmdElementwiseOperation
Spec = AmdMatmulSpec | AmdConvSpec | None


def input_counts(operation: Op, spec: Spec, count: int) -> tuple[int, int | None]:
    """Return how many float32 slots ``input_a`` and ``input_b`` hold (``None``: no input b)."""
    if isinstance(spec, AmdMatmulSpec):
        a = (spec.m - 1) * spec.a_stride0 + (spec.k - 1) * spec.a_stride1 + 1
        if operation is Op.MATMUL:
            return a, (spec.k - 1) * spec.b_stride0 + (spec.n - 1) * spec.b_stride1 + 1
        if operation is Op.ROW_ADD:
            return spec.m * spec.n, spec.n
        # COLUMN_SUM reads n columns; amd_vector's validator asks for k of them: both.
        columns = max(spec.k, spec.n)
        return (spec.m - 1) * spec.a_stride0 + (columns - 1) * spec.a_stride1 + 1, None
    if isinstance(spec, AmdConvSpec):
        x = spec.batch * spec.in_channels * spec.input_height * spec.input_width
        y = spec.batch * spec.out_channels * spec.output_height * spec.output_width
        w = spec.out_channels * spec.in_channels * spec.kernel_height * spec.kernel_width
        channels = spec.in_channels
        return {
            Op.CONV2D: (x, w),
            Op.MAX_POOL: (x, None),
            Op.AVG_POOL: (x, None),
            Op.BATCH_NORM: (x, 4 * channels),
            Op.MAX_POOL_WITH_INDICES: (x, 2 * y),
            Op.CONV2D_BACKWARD_INPUT: (y, w),
            Op.CONV2D_BACKWARD_WEIGHT: (y, x),
            Op.MAX_POOL_BACKWARD: (y, 2 * y),
            Op.BATCH_NORM_STATS: (x, None),
            Op.BATCH_NORM_BACKWARD_REDUCE: (x, x),
            Op.CHANNEL_AFFINE: (x, 2 * channels),
            Op.PLANE_BROADCAST: (spec.batch * channels, None),
        }[operation]
    unary = operation in {Op.RELU, Op.SUM, Op.RSQRT}
    return count, None if unary else (1 if operation is Op.SCALAR_MUL else count)


def _planes(
    spec: AmdConvSpec, flat: torch.Tensor, channels: int, size: tuple[int, int]
) -> torch.Tensor:
    return flat.view(spec.batch, channels, *size)


@dataclass(frozen=True, slots=True)
class Written:
    """What the kernel writes: its output (flat float32), and MAX_POOL_WITH_INDICES's indices."""

    values: torch.Tensor
    indices: torch.Tensor | None = None


def expected(  # noqa: C901, PLR0912, PLR0913, PLR0917 - one branch per operation, its arguments
    operation: Op,
    spec: Spec,
    alpha: float,
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
) -> Written:
    """Return what the kernel writes for flat float32 inputs ``a`` and ``b``.

    ``b`` is empty for an operation with no input b; ``out`` is the output's contents before
    the launch (``BATCH_NORM_BACKWARD_REDUCE`` reads it). ``alpha`` reaches the kernel as a
    float32 argument, so it is rounded to one here too (batch norm's epsilon of 1e-5 is not).
    """
    alpha = struct.unpack("<f", struct.pack("<f", alpha))[0]
    if isinstance(spec, AmdConvSpec):
        return _conv_expected(operation, spec, alpha, a, b, out)
    values: torch.Tensor
    if isinstance(spec, AmdMatmulSpec):
        m, k, n = spec.m, spec.k, spec.n
        if operation is Op.MATMUL:
            left = a.as_strided((m, k), (spec.a_stride0, spec.a_stride1)).double()
            right = b.as_strided((k, n), (spec.b_stride0, spec.b_stride1)).double()
            values = (left @ right).float()
        elif operation is Op.ROW_ADD:
            values = a.view(m, n) + alpha * b.view(1, n)
        else:
            values = a.as_strided((m, n), (spec.a_stride0, spec.a_stride1)).double().sum(0)
        return Written(values.float().flatten())
    match operation:
        case Op.ADD:
            values = a + alpha * b
        case Op.MUL:
            values = a * b
        case Op.RELU:
            values = torch.where(a < 0, torch.zeros_like(a), a)
        case Op.THRESHOLD_BACKWARD:
            values = torch.where(b <= 0, torch.zeros_like(a), a)  # threshold_backward at 0
        case Op.SUM:
            values = a.double().sum().float().view(1)
        case Op.SCALAR_MUL:
            values = a * b[0]
        case Op.RSQRT:
            values = torch.rsqrt(a)
        case _:
            raise AssertionError(operation)
    return Written(values)


def _conv_expected(  # noqa: C901, PLR0912, PLR0913, PLR0915, PLR0917 - one branch per operation
    operation: Op,
    spec: AmdConvSpec,
    alpha: float,
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
) -> Written:
    c_in, c_out = spec.in_channels, spec.out_channels
    hw = (spec.input_height, spec.input_width)
    out_hw = (spec.output_height, spec.output_width)
    kernel = (spec.kernel_height, spec.kernel_width)
    stride = (spec.stride_height, spec.stride_width)
    padding = (spec.pad_height, spec.pad_width)
    weight_shape = (c_out, c_in, *kernel)
    values: torch.Tensor
    match operation:
        case Op.CONV2D:
            x, w = _planes(spec, a, c_in, hw).double(), b.view(weight_shape).double()
            values = F.conv2d(x, w, stride=stride, padding=padding)
        case Op.MAX_POOL | Op.MAX_POOL_WITH_INDICES:
            x = _planes(spec, a, c_in, hw)[:, :c_out]
            values, indices = F.max_pool2d(x, kernel, stride, padding, return_indices=True)
            if operation is Op.MAX_POOL_WITH_INDICES:
                return Written(values.flatten(), indices.flatten())
        case Op.AVG_POOL:
            x = _planes(spec, a, c_in, hw)[:, :c_out].double()
            values = x.mean((2, 3), keepdim=True).expand(spec.batch, c_out, *out_hw)
        case Op.BATCH_NORM:
            x = _planes(spec, a, c_in, hw)[:, :c_out, : out_hw[0], : out_hw[1]].double()
            weight, bias, mean, var = b.view(4, c_in)[:, :c_out].double()
            values = F.batch_norm(x, mean, var, weight, bias, training=False, eps=alpha)
        case Op.CONV2D_BACKWARD_INPUT:
            dy, w = _planes(spec, a, c_out, out_hw).double(), b.view(weight_shape).double()
            x = torch.zeros(spec.batch, c_in, *hw, dtype=torch.float64, requires_grad=True)
            with torch.enable_grad():  # it may be called from inside a backward pass
                y = F.conv2d(x, w, stride=stride, padding=padding)
                (values,) = torch.autograd.grad(y, x, dy)
        case Op.CONV2D_BACKWARD_WEIGHT:
            dy, x = _planes(spec, a, c_out, out_hw).double(), _planes(spec, b, c_in, hw).double()
            w = torch.zeros(weight_shape, dtype=torch.float64, requires_grad=True)
            with torch.enable_grad():
                y = F.conv2d(x, w, stride=stride, padding=padding)
                (values,) = torch.autograd.grad(y, w, dy)
        case Op.MAX_POOL_BACKWARD:
            planes = spec.batch * c_in
            dy, indices = a.view(planes, -1).double(), b.view(torch.int64).view(planes, -1)
            values = torch.zeros(planes, hw[0] * hw[1], dtype=torch.float64)
            values.scatter_add_(1, indices, dy)
        case Op.BATCH_NORM_STATS:
            var, mean = torch.var_mean(_planes(spec, a, c_in, hw).double(), (0, 2, 3), correction=0)
            values = torch.cat((mean, var))
        case Op.BATCH_NORM_BACKWARD_REDUCE:
            dy, x = _planes(spec, a, c_in, hw).double(), _planes(spec, b, c_in, hw).double()
            mean, inverse_std = out.view(2, c_in).double()
            dot = (dy * (x - mean.view(1, c_in, 1, 1))).sum((0, 2, 3)) * inverse_std
            values = torch.cat((dy.sum((0, 2, 3)), dot))
        case Op.CHANNEL_AFFINE:
            table = b.view(2, c_in, 1, 1)  # [scale | shift]
            values = _planes(spec, a, c_in, hw) * table[0] + table[1]
        case Op.PLANE_BROADCAST:
            values = a.view(-1, 1).expand(-1, hw[0] * hw[1]) * alpha
        case _:
            raise AssertionError(operation)
    return Written(values.float().flatten())


def _floats(read: Callable[[int, int], bytes], va: int, count: int) -> torch.Tensor:
    if count == 0:  # no input b
        return torch.empty(0)
    return torch.frombuffer(bytearray(read(va, 4 * count)), dtype=torch.float32)


def run(  # noqa: PLR0913, PLR0917 - the kernel's arguments
    read: Callable[[int, int], bytes],
    write: Callable[[int, bytes], None],
    operation: Op,
    spec: Spec,
    input_a_va: int,
    input_b_va: int,
    output_va: int,
    count: int,
    alpha: float,
) -> None:
    """Do what the kernel would on memory ``read`` and ``write`` hold, by ``expected``."""
    a_count, b_count = input_counts(operation, spec, count)
    a = _floats(read, input_a_va, a_count)
    b = _floats(read, input_b_va, b_count or 0)
    out_count = 1 if operation is Op.SUM else count
    written = expected(operation, spec, alpha, a, b, _floats(read, output_va, out_count))
    assert written.values.numel() == out_count, (operation, written.values.numel(), out_count)
    write(output_va, written.values.contiguous().numpy().tobytes())
    if written.indices is not None:
        write(input_b_va, written.indices.contiguous().numpy().tobytes())


__all__ = ["Written", "expected", "input_counts", "run"]
