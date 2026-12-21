import math
import struct
from typing import TYPE_CHECKING, cast

import torch

from chestnut_py import _reserve_rng_state
from chestnut_py._op_common import (
    REDUCED_FLOATS,
    RUNTIME_DTYPES,
    SCALAR_UNPACK_FORMATS,
    Scalar,
    allocate_out,
    broadcast_strides,
    byte_range,
    clean_scalar,
    context_for,
    device_tensor,
    dtype_to_runtime,
    fill_,
    is_chestnut_tensor,
    is_dense,
    is_host_scalar,
    labelled,
    operand,
    promoted_binary_dtype,
    run_generic,
    scalar_value,
)
from chestnut_runtime import (
    GEMV_LOCAL_THREADS,
    GEMV_MAX_K,
    GEMV_ROWS_PER_GROUP,
    ROWS_MATMUL_LOCAL_THREADS,
    ROWS_MATMUL_MAX_K,
    ROWS_MATMUL_MAX_M,
    ROWS_MATMUL_MIN_M,
    ROWS_MATMUL_TILE_N,
    AmdElementwiseDType,
    AmdGenericOperation,
    AmdReduceOperation,
    recommend_reduce_splits,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from chestnut_py import MemoryContext

_OP = AmdGenericOperation
_FLOAT_ONLY = frozenset(
    {
        _OP.EXP,
        _OP.LOG,
        _OP.SQRT,
        _OP.RSQRT,
        _OP.SIGMOID,
        _OP.RECIPROCAL,
        _OP.TANH,
        _OP.SIN,
        _OP.COS,
        _OP.POW_SCALAR,
        _OP.ERF,
        _OP.ASIN,
        _OP.ACOS,
        _OP.ATAN,
        _OP.DIV,
        _OP.POW,
        _OP.ATAN2,
    }
)
_COMPARISONS = frozenset(
    {
        _OP.EQ,
        _OP.NE,
        _OP.LT,
        _OP.LE,
        _OP.GT,
        _OP.GE,
        _OP.LOGICAL_AND,
        _OP.LOGICAL_OR,
    }
)

_promoted_binary_dtype = promoted_binary_dtype
_labelled = labelled


def binary(
    op: AmdGenericOperation,
    self: object,
    other: object,
    *,
    alpha: Scalar = 1,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if not is_chestnut_tensor(self):
        if not is_chestnut_tensor(other):
            msg = "chestnut binary operations need a Chestnut tensor operand"
            raise TypeError(msg)
        # A host scalar on the left (e.g. rsub) takes the promoted dtype, as a wrapped number.
        self = device_tensor(self, other.device, torch.result_type(other, scalar_value(self)))
    computed = (
        torch.result_type(self, other)
        if isinstance(other, torch.Tensor)
        else torch.result_type(self, scalar_value(other))
    )
    if op in _FLOAT_ONLY and not computed.is_floating_point:
        computed = torch.get_default_dtype()
    dtype = torch.bool if op in _COMPARISONS else computed
    other_tensor = None if is_host_scalar(other) else device_tensor(other, self.device)
    scalar: int | float = clean_scalar(other) if other_tensor is None else 0
    # The kernel computes in FP32 only when an operand or the output is floating.
    if computed.is_floating_point and not dtype.is_floating_point:
        if not self.is_floating_point():
            self = self.to(computed)
        if other_tensor is not None and not other_tensor.is_floating_point():
            other_tensor = other_tensor.to(computed)
    sizes = torch.broadcast_shapes(self.shape, () if other_tensor is None else other_tensor.shape)
    output = allocate_out(out, sizes, dtype, self.device, dtype)
    inputs = (
        operand(self, broadcast_strides(self, sizes)),
        None
        if other_tensor is None
        else operand(other_tensor, broadcast_strides(other_tensor, sizes)),
    )
    return run_generic(op, output, inputs, (clean_scalar(alpha), scalar))


def unary(
    op: AmdGenericOperation,
    self: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    scalar: float = 0.0,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if dtype is None:
        dtype = self.dtype
        if op in _FLOAT_ONLY and not dtype.is_floating_point:
            dtype = torch.get_default_dtype()
    output = allocate_out(out, self.shape, dtype, self.device, dtype)
    return run_generic(
        op, output, (operand(self, broadcast_strides(self, self.shape)),), (scalar, 0.0)
    )


def where(
    condition: torch.Tensor, self: object, other: object, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    if condition.dtype is not torch.bool:
        msg = f"where expected a bool condition, got {condition.dtype}"
        raise RuntimeError(msg)
    device = condition.device
    first, second = device_tensor(self, device), device_tensor(other, device)
    dtype = torch.result_type(first, second)
    first, second = first.to(dtype), second.to(dtype)
    sizes = torch.broadcast_shapes(condition.shape, first.shape, second.shape)
    output = allocate_out(out, sizes, dtype, device, dtype)
    operands = tuple(operand(t, broadcast_strides(t, sizes)) for t in (condition, first, second))
    return run_generic(_OP.WHERE, output, operands)


def arange(  # noqa: PLR0913 - ATen factory schema
    start: object,
    end: object = None,
    step: object = 1,
    *,
    dtype: torch.dtype | None = None,
    layout: torch.layout | None = None,
    device: torch.device | None = None,
    pin_memory: bool | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    del layout, pin_memory
    if end is None:
        start, end = 0, start
    first, last, delta = (clean_scalar(value) for value in (start, end, step))
    if delta == 0 or (last - first) * delta < 0:
        msg = f"arange: invalid range start={first}, end={last}, step={delta}"
        raise RuntimeError(msg)
    floating = any(isinstance(value, float) for value in (first, last, delta))
    raw_count = (
        math.ceil((last - first) / delta)
        if floating
        else -(-(int(last) - int(first)) // int(delta))
    )
    count = max(raw_count, 0)
    if dtype is None:
        dtype = torch.get_default_dtype() if floating else torch.int64
    if out is None:
        out = torch.empty((count,), dtype=dtype, device=device or "chestnut")
    elif tuple(out.shape) != (count,):
        msg = f"chestnut arange needs an output of shape [{count}], got {list(out.shape)}"
        raise NotImplementedError(msg)
    return run_generic(_OP.ARANGE, out, (), (first, delta))


def copy_(self: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    try:
        broadcastable = torch.broadcast_shapes(src.shape, self.shape) == self.shape
    except RuntimeError:
        broadcastable = False
    if not broadcastable:
        msg = f"copy_ cannot broadcast a {list(src.shape)} source to {list(self.shape)}"
        raise RuntimeError(msg)
    (start, end), (src_start, src_end) = byte_range(self), byte_range(src)
    shared = src.untyped_storage().data_ptr() == self.untyped_storage().data_ptr()
    # Each element copied onto itself is safe, as in PyTorch's full-overlap rule.
    same_elements = (
        start == src_start
        and self.shape == src.shape
        and self.stride() == src.stride()
        and self.element_size() == src.element_size()
    )
    if shared and not same_elements and start < src_end and src_start < end:
        if is_dense(self) and is_dense(src):
            msg = (
                "unsupported operation: some elements of the input tensor and the written-to "
                "tensor refer to a single memory location. Please clone() the tensor before "
                "performing the operation."
            )
            raise RuntimeError(msg)
        staged = torch.empty(src.shape, dtype=src.dtype, device=src.device)
        run_generic(_OP.COPY, staged, (operand(src, src.stride()),))
        src = staged
    return run_generic(_OP.COPY, self, (operand(src, broadcast_strides(src, self.shape)),))


def copy_into(out: torch.Tensor, result: torch.Tensor) -> torch.Tensor:
    # Chestnut lacks resize_, so an empty out= adopts result's storage while other mismatches raise.
    if out.dtype != result.dtype:
        msg = f"Expected out tensor to have dtype {result.dtype}, but got {out.dtype} instead"
        raise RuntimeError(msg)
    if out.shape == result.shape:
        return copy_(out, result)
    if out.numel() == 0:
        return out.set_(result.untyped_storage(), 0, result.shape, result.stride())
    msg = (
        f"chestnut out= needs an empty or {tuple(result.shape)}-shaped output, "
        f"got shape {tuple(out.shape)}"
    )
    raise RuntimeError(msg)


def cat(
    tensors: "Sequence[torch.Tensor]", dim: int = 0, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    # PyTorch skips legacy 1-D empty tensors when concatenating.
    pieces = [tensor for tensor in tensors if tensor.dim() != 1 or tensor.numel() != 0]
    if not pieces:
        return torch.empty((0,), dtype=tensors[0].dtype, device=tensors[0].device)
    first = pieces[0]
    dim %= first.dim()
    sizes = list(first.shape)
    sizes[dim] = sum(piece.size(dim) for piece in pieces)
    dtype = first.dtype
    for piece in pieces[1:]:
        dtype = torch.promote_types(dtype, piece.dtype)
    output = allocate_out(out, sizes, dtype, first.device, dtype)
    offset = 0
    for piece in pieces:
        length = piece.size(dim)
        if length:
            copy_(output.narrow(dim, offset, length), device_tensor(piece, first.device))
        offset += length
    return output


def _reduce_dims(tensor: torch.Tensor, dims: "Sequence[int] | None") -> list[int]:
    if tensor.dim() == 0:
        return []
    if dims is None or len(dims) == 0:
        return list(range(tensor.dim()))
    return sorted({dim % tensor.dim() for dim in dims})


_REDUCE_OPS: dict[AmdGenericOperation | AmdReduceOperation, AmdReduceOperation] = {
    _OP.SUM: AmdReduceOperation.SUM,
    _OP.AMAX: AmdReduceOperation.AMAX,
    _OP.AMIN: AmdReduceOperation.AMIN,
    _OP.ARGMAX: AmdReduceOperation.ARGMAX,
    _OP.ARGMIN: AmdReduceOperation.ARGMIN,
    AmdReduceOperation.PROD: AmdReduceOperation.PROD,
}


def _run_reduce(  # noqa: PLR0913, PLR0917 - explicit reduction dispatch contract
    op: AmdGenericOperation | AmdReduceOperation,
    output: torch.Tensor,
    source: torch.Tensor,
    source_strides: "Sequence[int]",
    extent: int,
    stride: int,
) -> torch.Tensor:
    if output.numel() == 0:
        return output
    ctx = context_for(output)
    sizes = tuple(output.shape)
    src_op = operand(source, source_strides)
    out_op = operand(output, output.stride())
    reduce_op = _REDUCE_OPS[op]
    splits = recommend_reduce_splits(output.numel(), extent)
    if splits == 1:
        ctx.run_amd_reduce(int(reduce_op), sizes, out_op, src_op, extent, stride)
        return output
    if op is _OP.SUM and (source.is_floating_point() or output.is_floating_point()):
        partial = torch.empty((*sizes, splits, 2), dtype=torch.float32, device=output.device)
        partial_strides = partial.stride()[:-2]
        ctx.run_amd_reduce(
            int(AmdReduceOperation.SUM_PARTIAL),
            sizes,
            operand(partial, partial_strides),
            src_op,
            extent,
            stride,
            splits=splits,
        )
        ctx.run_amd_reduce(
            int(AmdReduceOperation.SUM_COMBINE),
            sizes,
            out_op,
            operand(partial, partial_strides),
            splits,
            2,
        )
        return output
    if op in {_OP.SUM, _OP.AMAX, _OP.AMIN, AmdReduceOperation.PROD}:
        work_dtype = (
            torch.float32
            if (source.is_floating_point() or output.is_floating_point())
            else torch.int64
        )
        partial = torch.empty((*sizes, splits), dtype=work_dtype, device=output.device)
        partial_strides = partial.stride()[:-1]
        ctx.run_amd_reduce(
            int(reduce_op),
            sizes,
            operand(partial, partial_strides),
            src_op,
            extent,
            stride,
            splits=splits,
        )
        ctx.run_amd_reduce(
            int(reduce_op),
            sizes,
            out_op,
            operand(partial, partial_strides),
            splits,
            1,
        )
        return output
    is_max = op is _OP.ARGMAX
    val_dtype = torch.float32 if source.is_floating_point() else torch.int64
    partial_val = torch.empty((*sizes, splits), dtype=val_dtype, device=output.device)
    partial_idx = torch.empty((*sizes, splits), dtype=torch.int64, device=output.device)
    partial_strides = partial_val.stride()[:-1]
    ctx.run_amd_reduce(
        int(AmdReduceOperation.ARGMAX_PARTIAL if is_max else AmdReduceOperation.ARGMIN_PARTIAL),
        sizes,
        operand(partial_val, partial_strides),
        src_op,
        extent,
        stride,
        splits=splits,
        out_aux_va=partial_idx.data_ptr(),
    )
    ctx.run_amd_reduce(
        int(AmdReduceOperation.ARGMAX_COMBINE if is_max else AmdReduceOperation.ARGMIN_COMBINE),
        sizes,
        out_op,
        operand(partial_val, partial_strides),
        splits,
        1,
        in1_va=partial_idx.data_ptr(),
    )
    return output


def reduce(
    op: AmdGenericOperation | AmdReduceOperation,
    self: torch.Tensor,
    dims: "Sequence[int] | None",
    *,
    keepdim: bool = False,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    axes = _reduce_dims(self, dims)
    if dtype is None:
        integral = not self.dtype.is_floating_point
        promotes = op in (_OP.SUM, AmdReduceOperation.PROD)
        dtype = torch.int64 if promotes and integral else self.dtype
    work = torch.float32 if dtype in REDUCED_FLOATS else dtype
    current = self
    remaining = list(axes)
    while remaining:
        last = remaining.pop()
        first = last
        # Merge adjacent reduced axes laid out contiguously into one strided loop.
        while (
            remaining
            and remaining[-1] == first - 1
            and current.stride(first - 1) == (current.stride(first) * current.size(first))
        ):
            first = remaining.pop()
        extent = math.prod(current.shape[first : last + 1])
        sizes = (*current.shape[:first], *current.shape[last + 1 :])
        strides = (*current.stride()[:first], *current.stride()[last + 1 :])
        result_dtype = dtype if not remaining else work
        if extent == 0:
            if op not in (_OP.SUM, AmdReduceOperation.PROD):
                msg = f"{op.name.lower()}(): cannot reduce over a zero-size dimension"
                raise IndexError(msg)
            identity = 1 if op is AmdReduceOperation.PROD else 0
            current = fill_(torch.empty(sizes, dtype=result_dtype, device=self.device), identity)
            continue
        result = torch.empty(sizes, dtype=result_dtype, device=self.device)
        stride = current.stride(last)
        _run_reduce(op, result, current, strides, extent, stride)
        current = result
    if not axes:
        current = unary(_OP.COPY, self, dtype=dtype)
    elif current.dtype != dtype:
        current = current.to(dtype)
    if keepdim:
        for axis in axes:
            current = current.unsqueeze(axis)
    return current


def arg_reduce(
    op: AmdGenericOperation,
    self: torch.Tensor,
    dim: int | None = None,
    keepdim: bool = False,
) -> torch.Tensor:
    if self.numel() == 0:
        msg = f"{op.name.lower()}(): expected a nonempty input"
        raise IndexError(msg)
    if dim is None or self.dim() == 0:
        source = self.reshape(-1)
        sizes: tuple[int, ...] = ()
        strides: tuple[int, ...] = ()
        extent, stride = source.numel(), source.stride(0)
    else:
        dim %= self.dim()
        source = self
        sizes = (*self.shape[:dim], *self.shape[dim + 1 :])
        strides = (*self.stride()[:dim], *self.stride()[dim + 1 :])
        extent, stride = self.size(dim), self.stride(dim)
    output = torch.empty(sizes, dtype=torch.int64, device=self.device)
    _run_reduce(op, output, source, strides, extent, stride)
    if keepdim:
        if dim is None:
            return output.reshape((1,) * self.dim())
        return output.unsqueeze(dim)
    return output


def var(
    self: torch.Tensor,
    dim: "Sequence[int] | None" = None,
    *,
    correction: Scalar | None = None,
    keepdim: bool = False,
) -> torch.Tensor:
    variance, _ = var_mean(self, dim, correction=correction, keepdim=keepdim)
    return variance


def var_mean(
    self: torch.Tensor,
    dim: "Sequence[int] | None" = None,
    *,
    correction: Scalar | None = None,
    keepdim: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if self.dtype in REDUCED_FLOATS:
        wide_var, wide_mean = var_mean(
            self.to(torch.float32), dim, correction=correction, keepdim=keepdim
        )
        return wide_var.to(self.dtype), wide_mean.to(self.dtype)
    axes = _reduce_dims(self, dim)
    count = math.prod(self.size(axis) for axis in axes)
    avg_keep = mean(self, axes, keepdim=True)
    centered = binary(_OP.SUB, self, avg_keep)
    squares = binary(_OP.MUL, centered, centered)
    total = reduce(_OP.SUM, squares, axes, keepdim=keepdim)
    variance = binary(_OP.DIV, total, max(count - (1 if correction is None else correction), 0))
    if keepdim:
        return variance, avg_keep
    result_mean = avg_keep
    for axis in reversed(axes):
        result_mean = result_mean.squeeze(axis)
    return variance, result_mean


def uniform_(
    self: torch.Tensor,
    low: float = 0.0,
    high: float = 1.0,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    sample = torch.rand(self.shape, generator=generator, device=self.device)
    return copy_(self, binary(_OP.ADD, binary(_OP.MUL, sample, high - low), low))


def native_dropout(
    self: torch.Tensor,
    p: float,
    train: bool | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not 0.0 <= p <= 1.0:
        msg = f"dropout probability has to be between 0 and 1, but got {p}"
        raise RuntimeError(msg)
    if not bool(train) or p == 0.0:
        mask = fill_(torch.empty(self.shape, dtype=torch.bool, device=self.device), 1)
        return self, mask
    if p == 1.0:
        out = fill_(torch.empty(self.shape, dtype=self.dtype, device=self.device), 0.0)
        mask = fill_(torch.empty(self.shape, dtype=torch.bool, device=self.device), 0)
        return out, mask
    if not self.dtype.is_floating_point:
        msg = "result type Float can't be cast to the desired output type Long"
        raise RuntimeError(msg)
    mask = torch.empty(self.shape, dtype=torch.bool, device=self.device)
    out = torch.empty(self.shape, dtype=self.dtype, device=self.device)
    if self.numel() == 0:
        return out, mask
    seed, offset = _reserve_rng_state(self.numel())
    base = (seed + offset) & 0xFFFFFFFFFFFFFFFF
    extras = (base & 0xFFFFFFFF, (base >> 32) & 0xFFFFFFFF, 0, -1)
    run_generic(_OP.DROPOUT_MASK, mask, (), (float(p), 0.0), extras)
    scale = 1.0 / (1.0 - p)
    run_generic(
        _OP.MASKED_SCALE,
        out,
        (
            operand(self, broadcast_strides(self, self.shape)),
            operand(mask, broadcast_strides(mask, self.shape)),
        ),
        (scale, 0.0),
    )
    return out, mask


def native_dropout_backward(
    grad_output: torch.Tensor, mask: torch.Tensor, scale: float
) -> torch.Tensor:
    out = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
    if grad_output.numel() == 0:
        return out
    bool_mask = mask if mask.dtype is torch.bool else mask.to(torch.bool)
    run_generic(
        _OP.MASKED_SCALE,
        out,
        (
            operand(grad_output, broadcast_strides(grad_output, grad_output.shape)),
            operand(bool_mask, broadcast_strides(bool_mask, grad_output.shape)),
        ),
        (float(scale), 0.0),
    )
    return out


def mean(
    self: torch.Tensor,
    dims: "Sequence[int] | None",
    *,
    keepdim: bool = False,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    out_dtype = dtype or self.dtype
    if not out_dtype.is_floating_point:
        msg = f"mean(): could not infer output dtype; got {self.dtype}"
        raise RuntimeError(msg)
    work = torch.float32 if out_dtype in REDUCED_FLOATS else out_dtype
    axes = _reduce_dims(self, dims)
    total = reduce(_OP.SUM, self, axes, keepdim=keepdim, dtype=work)
    count = math.prod(self.size(axis) for axis in axes)
    quotient = binary(_OP.DIV, total, count)
    return quotient if work == out_dtype else quotient.to(out_dtype)


_WMMA_RANK_2 = 2
_WMMA_RANK_3 = 3
# One GEMV dispatch counts at most 2**32 - 1 threads, one 32-lane wave per row.
_GEMV_MAX_N = (0xFFFFFFFF // GEMV_LOCAL_THREADS) * GEMV_ROWS_PER_GROUP
# One rows-matmul dispatch counts at most 2**32 - 1 threads, one group per 16 weight rows.
_ROWS_MATMUL_MAX_N = (0xFFFFFFFF // ROWS_MATMUL_LOCAL_THREADS) * ROWS_MATMUL_TILE_N


def _takes_gemv(self: torch.Tensor, other: torch.Tensor) -> bool:
    """One contiguous row times the transposed view of a contiguous row-major ``[n][k]`` weight.

    That is what ``F.linear(x, W)`` and ``x @ W.T`` hand ``mm`` when a model decodes one token.
    """
    k, n = other.shape[-2:]
    return (
        self.numel() == k  # one row: m and the batch are 1
        and self.is_contiguous()
        and other.mT.is_contiguous()
        and k <= GEMV_MAX_K
        and n <= _GEMV_MAX_N
    )


def _run_gemv(
    self: torch.Tensor, other: torch.Tensor, output: torch.Tensor, *, fp32_out: bool
) -> torch.Tensor | None:
    """Write ``self @ other`` into ``output`` on the GEMV kernel if it takes the case, else None."""
    if not _takes_gemv(self, other):
        return None
    k = self.size(-1)
    n = other.size(-1)
    context_for(output).run_amd_gemv(
        dtype_to_runtime(self),
        (n, k),
        other.data_ptr(),
        self.data_ptr(),
        output.data_ptr(),
        out_dtype=AmdElementwiseDType.FP32 if fp32_out else None,
    )
    return output


def _takes_rows_matmul(self: torch.Tensor, other: torch.Tensor) -> bool:
    """2 to 32 contiguous rows times the transposed view of a row-major ``[n][k]`` weight.

    That is what ``F.linear(x, W)`` and ``x @ W.T`` hand ``mm`` when a model decodes a few
    streams at once. A batch of one is the same product; more batches have a weight each.
    """
    m, k = self.shape[-2:]
    n = other.size(-1)
    return (
        self.numel() == m * k  # the batch is 1
        and ROWS_MATMUL_MIN_M <= m <= ROWS_MATMUL_MAX_M
        and self.is_contiguous()
        and other.mT.is_contiguous()
        and k <= ROWS_MATMUL_MAX_K
        and n <= _ROWS_MATMUL_MAX_N
    )


def _run_rows_matmul(
    self: torch.Tensor, other: torch.Tensor, output: torch.Tensor, *, fp32_out: bool
) -> torch.Tensor | None:
    """Write ``self @ other`` into ``output`` on the rows kernel if it takes the case, else None."""
    if not _takes_rows_matmul(self, other):
        return None
    m, k = self.shape[-2:]
    n = other.size(-1)
    context_for(output).run_amd_rows_matmul(
        dtype_to_runtime(self),
        (m, n, k),
        self.data_ptr(),
        other.data_ptr(),
        output.data_ptr(),
        out_dtype=AmdElementwiseDType.FP32 if fp32_out else None,
    )
    return output


def _run_few_rows(
    self: torch.Tensor, other: torch.Tensor, output: torch.Tensor, *, fp32_out: bool
) -> torch.Tensor | None:
    """Write ``self @ other`` into ``output`` on the one-row or the rows kernel, else None."""
    for run in (_run_gemv, _run_rows_matmul):
        if (result := run(self, other, output, fp32_out=fp32_out)) is not None:
            return result
    return None


def _wmma_strides(tensor: torch.Tensor, *, batched: bool) -> tuple[int, int, int]:
    row, column = tensor.stride()[-2:]
    return (tensor.stride(0) if batched else 0, row, column)


def wmma_matmul(
    self: torch.Tensor, other: torch.Tensor, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    rank = self.dim()
    if rank not in {_WMMA_RANK_2, _WMMA_RANK_3} or other.dim() != rank:
        msg = (
            "chestnut WMMA matmul expects two 2-D or two 3-D tensors, "
            f"got {rank}-D and {other.dim()}-D"
        )
        raise RuntimeError(msg)
    if self.dtype != other.dtype:
        if rank == _WMMA_RANK_2:
            msg = (
                f"expected m1 and m2 to have the same dtype, but got: {self.dtype} != {other.dtype}"
            )
        else:
            msg = f"expected scalar type {self.dtype} but found {other.dtype}"
        raise RuntimeError(msg)
    if self.dtype not in REDUCED_FLOATS:
        msg = f"chestnut WMMA matmul supports only bfloat16 and float16, got {self.dtype}"
        raise NotImplementedError(msg)
    if out_dtype not in {None, self.dtype, torch.float32}:
        msg = f"chestnut WMMA matmul output must be {self.dtype} or float32, got {out_dtype}"
        raise NotImplementedError(msg)
    fp32_out = out_dtype is torch.float32
    batched = rank == _WMMA_RANK_3
    batch = self.size(0) if batched else 1
    m, k = self.shape[-2:]
    n = other.size(-1)
    if (batched and other.size(0) != batch) or other.size(-2) != k:
        shapes = f"{list(self.shape)} @ {list(other.shape)}"
        msg = (
            f"batch matrices cannot be multiplied: {shapes}"
            if batched
            else f"mm: mat1 and mat2 shapes cannot be multiplied ({m}x{k} and {other.size(0)}x{n})"
        )
        raise RuntimeError(msg)
    output = torch.empty(
        (batch, m, n) if batched else (m, n),
        dtype=torch.float32 if fp32_out else self.dtype,
        device=self.device,
    )
    if output.numel() == 0:
        return output
    if k == 0:
        return fill_(output, 0)

    few_rows = _run_few_rows(self, other, output, fp32_out=fp32_out)
    if few_rows is not None:
        return few_rows

    # The kernel needs positive output strides, even on a size-1 batch dimension.
    out_strides = _wmma_strides(output, batched=batched) if batched else (m * n, n, 1)
    context_for(output).run_amd_wmma_matmul(
        dtype_to_runtime(self),
        (batch, m, n, k),
        (self.data_ptr(), _wmma_strides(self, batched=batched)),
        (other.data_ptr(), _wmma_strides(other, batched=batched)),
        (output.data_ptr(), out_strides),
        out_dtype=AmdElementwiseDType.FP32 if fp32_out else None,
    )
    return output


def wmma_addmm(bias: torch.Tensor, mat1: torch.Tensor, mat2: torch.Tensor) -> torch.Tensor:
    output = wmma_matmul(mat1, mat2)
    if bias.dim() != 1 or bias.size(0) != output.size(1) or bias.dtype != output.dtype:
        msg = (
            "chestnut addmm needs a 1-D bias matching the output columns and dtype, "
            f"got {list(bias.shape)} {bias.dtype} for {list(output.shape)} {output.dtype}"
        )
        raise RuntimeError(msg)
    return binary(_OP.ADD, output, bias, out=output)


def _unsupported_out_dtype(*_args: object, **_kwargs: object) -> torch.Tensor:
    msg = "chestnut matmul does not support the out_dtype overloads"
    raise NotImplementedError(msg)


def bmm(self: torch.Tensor, mat2: torch.Tensor) -> torch.Tensor:
    if self.dtype in REDUCED_FLOATS or mat2.dtype in REDUCED_FLOATS:
        return wmma_matmul(self, mat2)
    if self.dim() != _WMMA_RANK_3 or mat2.dim() != _WMMA_RANK_3:
        msg = "bmm expects 3-D tensors"
        raise RuntimeError(msg)
    batch, rows, inner = self.shape
    if mat2.size(0) != batch or mat2.size(1) != inner:
        msg = f"bmm shape mismatch: {list(self.shape)} @ {list(mat2.shape)}"
        raise RuntimeError(msg)
    if self.dtype != mat2.dtype or not self.dtype.is_floating_point:
        msg = f"chestnut bmm needs matching floating dtypes, got {self.dtype} and {mat2.dtype}"
        raise NotImplementedError(msg)
    output = torch.empty((batch, rows, mat2.size(2)), dtype=self.dtype, device=self.device)
    if output.numel() == 0:
        return output
    if inner == 0:
        return fill_(output, 0)
    if self.dtype is torch.float32 and min(self.stride()) >= 0 and min(mat2.stride()) >= 0:
        cols = mat2.size(2)
        out_strides = (rows * cols, cols, 1)
        context_for(output).run_amd_fp32_matmul(
            (batch, rows, cols, inner),
            (self.data_ptr(), (self.stride(0), self.stride(1), self.stride(2))),
            (mat2.data_ptr(), (mat2.stride(0), mat2.stride(1), mat2.stride(2))),
            (output.data_ptr(), out_strides),
        )
        return output
    left = (self.stride(0), self.stride(1), 0)
    right = (mat2.stride(0), 0, mat2.stride(2))
    extras = (inner, self.stride(2), mat2.stride(1), -1)
    return run_generic(_OP.DOT, output, (operand(self, left), operand(mat2, right)), extras=extras)


def _index_tensor(index: torch.Tensor) -> torch.Tensor:
    if index.dtype is torch.bool:
        msg = "chestnut indexing does not support boolean masks"
        raise NotImplementedError(msg)
    if index.dtype is not torch.int64:
        msg = f"chestnut indexing needs int64 indices, got {index.dtype}"
        raise NotImplementedError(msg)
    return index


def _index_bounds(index: torch.Tensor) -> tuple[int, int]:
    flat = index.reshape(-1)
    bounds = torch.empty(2, dtype=torch.int64, device=index.device)
    for slot, op in enumerate((_OP.AMIN, _OP.AMAX)):
        run_generic(
            op,
            bounds[slot],
            (operand(flat, ()),),
            extras=(flat.numel(), flat.stride(0), 0, -1),
        )
    data = context_for(bounds).read_va(bounds.data_ptr(), 16)
    low, high = struct.unpack("<qq", data)
    return low, high


def _captured_index(
    context: "MemoryContext", index: torch.Tensor, size: int, *, wrap: bool
) -> torch.Tensor:
    # Record bounds checks into the graph's error word (checked on sync); kernels guard accesses.
    low = -size if wrap else 0
    outside = binary(_OP.LOGICAL_OR, binary(_OP.LT, index, low), binary(_OP.GE, index, size))
    flag = reduce(_OP.AMAX, outside.to(torch.int64), None)
    word = context.capture_error_word()
    if not isinstance(word, torch.Tensor):
        word = torch.zeros(1, dtype=torch.int64, device=index.device)
        context.set_capture_error_word(word.data_ptr(), word)
    binary(_OP.MAXIMUM, word, flag, out=word)
    if wrap:
        index = where(binary(_OP.LT, index, 0), binary(_OP.ADD, index, size), index)
    return index


def checked_index(index: torch.Tensor, size: int, *, wrap: bool) -> torch.Tensor:
    index = _index_tensor(index)
    if index.numel() == 0:
        return index
    context = context_for(index)
    if context.is_capturing():
        return _captured_index(context, index, size, wrap=wrap)
    low, high = _index_bounds(index)
    if high >= size or low < (-size if wrap else 0):
        bad = high if high >= size else low
        msg = f"index {bad} is out of bounds for dimension with size {size}"
        raise IndexError(msg)
    if low < 0:
        index = where(binary(_OP.LT, index, 0), binary(_OP.ADD, index, size), index)
    return index


def gather(
    self: torch.Tensor, dim: int, index: torch.Tensor, *, sparse_grad: bool = False
) -> torch.Tensor:
    del sparse_grad
    if self.dim() == 0 or index.dim() != self.dim():
        msg = "chestnut gather needs index and input of the same nonzero rank"
        raise NotImplementedError(msg)
    dim %= self.dim()
    if any(index.size(d) > self.size(d) for d in range(self.dim()) if d != dim):
        msg = f"gather index {list(index.shape)} exceeds input {list(self.shape)}"
        raise RuntimeError(msg)
    index = checked_index(index, self.size(dim), wrap=False)
    output = torch.empty(index.shape, dtype=self.dtype, device=self.device)
    source = list(self.stride())
    source[dim] = 0
    operands = (operand(self, source), operand(index, index.stride()))
    return run_generic(
        _OP.GATHER, output, operands, extras=(self.stride(dim), self.size(dim), 0, -1)
    )


def gather_rows(
    self: torch.Tensor, dim: int, index: torch.Tensor, index_shape: "Sequence[int]"
) -> torch.Tensor:
    pre, post = self.shape[:dim], self.shape[dim + 1 :]
    sizes = (*pre, *index_shape, *post)
    output = torch.empty(sizes, dtype=self.dtype, device=self.device)
    source = (*self.stride()[:dim], *(0,) * len(index_shape), *self.stride()[dim + 1 :])
    rows = index.reshape(tuple(index_shape))
    index_strides = (*(0,) * dim, *rows.stride(), *(0,) * len(post))
    operands = (operand(self, source), operand(rows, index_strides))
    return run_generic(
        _OP.GATHER, output, operands, extras=(self.stride(dim), self.size(dim), 0, -1)
    )


def index_select(self: torch.Tensor, dim: int, index: torch.Tensor) -> torch.Tensor:
    if self.dim() == 0 or index.dim() > 1:
        msg = "chestnut index_select needs a nonzero-rank input and a 0-D or 1-D index"
        raise NotImplementedError(msg)
    dim %= self.dim()
    index = checked_index(index, self.size(dim), wrap=False)
    return gather_rows(self, dim, index, (index.numel(),))


def single_index(
    self: torch.Tensor, indices: "Sequence[torch.Tensor | None]"
) -> tuple[int, torch.Tensor]:
    present = [(dim, index) for dim, index in enumerate(indices) if index is not None]
    if len(present) != 1 or self.dim() == 0:
        msg = "chestnut advanced indexing supports exactly one index tensor"
        raise NotImplementedError(msg)
    return present[0]


def int_index_put(  # noqa: PLR0913 - mirrors index_put signature
    self: torch.Tensor,
    dim: int,
    index_tensor: torch.Tensor,
    values: torch.Tensor,
    accumulate: bool = False,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if dim != 0:
        msg = "chestnut index_put supports an index tensor on dimension 0 only"
        raise NotImplementedError(msg)
    if values.dtype != self.dtype:
        msg = f"index_put values dtype {values.dtype} must match {self.dtype}"
        raise RuntimeError(msg)
    index_tensor = checked_index(index_tensor.to(self.device), self.size(0), wrap=True)
    flat = index_tensor.reshape(-1)
    count = flat.numel()
    rows = device_tensor(values, self.device).expand((*index_tensor.shape, *self.shape[1:]))
    rows = rows.reshape(count, *self.shape[1:])
    output = torch.empty_like(self) if out is None else out
    operands = (
        operand(self, self.stride()),
        operand(flat, (0,) * self.dim()),
        operand(rows, (0, *rows.stride()[1:])),
    )
    extras = (count, flat.stride(0) if count else 0, rows.stride(0) if count else 0, 0)
    if count == 0:
        return output if out is self else copy_(output, self)
    return run_generic(_OP.INDEX_PUT, output, operands, (1.0 if accumulate else 0.0, 0.0), extras)


def scatter_value(
    self: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    value: object,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if self.dim() == 0 or index.dim() != self.dim():
        msg = "chestnut scatter needs index and input of the same nonzero rank"
        raise NotImplementedError(msg)
    dim %= self.dim()
    if any(index.size(d) != self.size(d) for d in range(self.dim()) if d != dim):
        msg = "chestnut scatter needs index to match the input outside the scatter dimension"
        raise NotImplementedError(msg)
    index = checked_index(index, self.size(dim), wrap=False)
    output = torch.empty_like(self) if out is None else out
    index_strides = list(index.stride())
    index_strides[dim] = 0
    operands = (operand(self, self.stride()), operand(index, index_strides))
    extras = (index.size(dim), index.stride(dim), 0, dim)
    return run_generic(_OP.SCATTER_VALUE, output, operands, (clean_scalar(value), 0), extras)


def local_scalar_dense(self: torch.Tensor) -> Scalar:
    if self.numel() != 1:
        msg = f"a Tensor with {self.numel()} elements cannot be converted to Scalar"
        raise RuntimeError(msg)
    fmt = SCALAR_UNPACK_FORMATS.get(self.dtype)
    if fmt is None:
        msg = f"chestnut cannot read back dtype {self.dtype}"
        raise NotImplementedError(msg)
    data = context_for(self).read_va(self.data_ptr(), self.element_size())
    if self.dtype is torch.bfloat16:
        # BF16 is the high half of an FP32: widen by shifting the 2 bytes left by 16.
        (bits,) = struct.unpack("<H", data)
        return cast("Scalar", struct.unpack("<f", struct.pack("<I", bits << 16))[0])
    return cast("Scalar", struct.unpack(fmt, data)[0])


# Entry points called by native C++ fast paths when strided/broadcasting/dtype fallback is needed.
def add(self: torch.Tensor, other: object, alpha: Scalar = 1) -> torch.Tensor:
    return binary(_OP.ADD, self, other, alpha=alpha)


def add_(self: torch.Tensor, other: object, alpha: Scalar = 1) -> torch.Tensor:
    return binary(_OP.ADD, self, other, alpha=alpha, out=self)


def sub(self: torch.Tensor, other: object, alpha: Scalar = 1) -> torch.Tensor:
    return binary(_OP.SUB, self, other, alpha=alpha)


def sub_(self: torch.Tensor, other: object, alpha: Scalar = 1) -> torch.Tensor:
    return binary(_OP.SUB, self, other, alpha=alpha, out=self)


def mul(self: torch.Tensor, other: object) -> torch.Tensor:
    return binary(_OP.MUL, self, other)


def mul_(self: torch.Tensor, other: object) -> torch.Tensor:
    return binary(_OP.MUL, self, other, out=self)


def div(self: torch.Tensor, other: object) -> torch.Tensor:
    return binary(_OP.DIV, self, other)


def neg(self: torch.Tensor) -> torch.Tensor:
    return unary(_OP.NEG, self)


def neg_(self: torch.Tensor) -> torch.Tensor:
    return unary(_OP.NEG, self, out=self)


def relu(self: torch.Tensor) -> torch.Tensor:
    return binary(_OP.MAXIMUM, self, 0)


def relu_(self: torch.Tensor) -> torch.Tensor:
    return binary(_OP.MAXIMUM, self, 0, out=self)


def _widened(self: torch.Tensor, dtype: torch.dtype | None) -> torch.dtype | None:
    return dtype if dtype is torch.float32 and self.dtype in REDUCED_FLOATS else None


def sum_dims(
    self: torch.Tensor,
    dims: "Sequence[int] | None",
    keepdim: bool,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return reduce(_OP.SUM, self, dims, keepdim=keepdim, dtype=_widened(self, dtype))


def mean_dims(
    self: torch.Tensor,
    dims: "Sequence[int] | None",
    keepdim: bool,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return mean(self, dims, keepdim=keepdim, dtype=_widened(self, dtype))


_UNARY_OPS = {
    "exp": _OP.EXP,
    "log": _OP.LOG,
    "sqrt": _OP.SQRT,
    "rsqrt": _OP.RSQRT,
    "sigmoid": _OP.SIGMOID,
    "reciprocal": _OP.RECIPROCAL,
    "tanh": _OP.TANH,
    "sin": _OP.SIN,
    "cos": _OP.COS,
    "abs": _OP.ABS,
    "erf": _OP.ERF,
    "asin": _OP.ASIN,
    "acos": _OP.ACOS,
    "atan": _OP.ATAN,
}
_ROUNDING_OPS = {
    "ceil": _OP.CEIL,
    "floor": _OP.FLOOR,
    "trunc": _OP.TRUNC,
    "round": _OP.ROUND,
}
_BINARY_OPS = {
    "maximum": _OP.MAXIMUM,
    "minimum": _OP.MINIMUM,
    "logical_and": _OP.LOGICAL_AND,
    "logical_or": _OP.LOGICAL_OR,
}
_BITWISE_BINARY_OPS = {
    "bitwise_and": _OP.BITWISE_AND,
    "bitwise_or": _OP.BITWISE_OR,
    "bitwise_xor": _OP.BITWISE_XOR,
}
_SHIFT_OPS = {
    "bitwise_left_shift": _OP.BITWISE_LEFT_SHIFT,
    "bitwise_right_shift": _OP.BITWISE_RIGHT_SHIFT,
}
_MODULO_OPS = {
    "fmod": _OP.FMOD,
    "remainder": _OP.REMAINDER,
}
_COMPARISON_OPS = {
    "eq": _OP.EQ,
    "ne": _OP.NE,
    "lt": _OP.LT,
    "le": _OP.LE,
    "gt": _OP.GT,
    "ge": _OP.GE,
}


def _register_bitwise_and_shifts(impls: "dict[str, Callable[..., object]]") -> None:
    for name, op in _BITWISE_BINARY_OPS.items():
        for ov in ("Tensor", "Scalar"):
            impls[f"{name}.{ov}"] = lambda self, other, op=op, name=name: _bitwise_binary(
                op, name, self, other
            )
            impls[f"{name}_.{ov}"] = lambda self, other, op=op, name=name: _bitwise_binary(
                op, name, self, other, out=self
            )
            impls[f"{name}.{ov}_out"] = lambda self, other, *, out, op=op, name=name: (
                _bitwise_binary(op, name, self, other, out=out)
            )
        impls[f"{name}.Scalar_Tensor"] = lambda self, other, op=op, name=name: _bitwise_binary(
            op, name, self, other
        )
    for name, op in _SHIFT_OPS.items():
        for ov in ("Tensor", "Tensor_Scalar"):
            impls[f"{name}.{ov}"] = lambda self, other, op=op, name=name: _shift_binary(
                op, name, self, other
            )
            impls[f"{name}_.{ov}"] = lambda self, other, op=op, name=name: _shift_binary(
                op, name, self, other, out=self
            )
            impls[f"{name}.{ov}_out"] = lambda self, other, *, out, op=op, name=name: _shift_binary(
                op, name, self, other, out=out
            )
        impls[f"{name}.Scalar_Tensor"] = lambda self, other, op=op, name=name: _shift_binary(
            op, name, self, other
        )
    for dunder, op, label in (
        ("__lshift__", _OP.BITWISE_LEFT_SHIFT, "bitwise_left_shift"),
        ("__rshift__", _OP.BITWISE_RIGHT_SHIFT, "bitwise_right_shift"),
    ):
        for ov in ("Tensor", "Scalar"):
            impls[f"{dunder}.{ov}"] = lambda self, other, op=op, label=label: _shift_binary(
                op, label, self, other
            )
            in_place = f"__i{dunder[2:]}"
            impls[f"{in_place}.{ov}"] = lambda self, other, op=op, label=label: _shift_binary(
                op, label, self, other, out=self
            )


def _impls() -> "dict[str, Callable[..., object]]":
    impls: dict[str, Callable[..., object]] = {}
    for name, op in _UNARY_OPS.items():
        impls[name] = lambda self, op=op: unary(op, self)
        impls[f"{name}_"] = lambda self, op=op: unary(op, self, out=self)
        impls[f"{name}.out"] = lambda self, *, out, op=op: unary(op, self, out=out)
    for name, op in _ROUNDING_OPS.items():
        impls[name] = lambda self, op=op, name=name: _rounding_unary(op, name, self)
        impls[f"{name}_"] = lambda self, op=op, name=name: _rounding_unary(op, name, self, out=self)
        impls[f"{name}.out"] = lambda self, *, out, op=op, name=name: _rounding_unary(
            op, name, self, out=out
        )
    for name, op in _BINARY_OPS.items():
        impls[name] = lambda self, other, op=op: binary(op, self, other)
        impls[f"{name}.out"] = lambda self, other, *, out, op=op: binary(op, self, other, out=out)
    _register_bitwise_and_shifts(impls)
    for name, op in _MODULO_OPS.items():
        for ov in ("Tensor", "Scalar"):
            impls[f"{name}.{ov}"] = lambda self, other, op=op, name=name: _modulo_binary(
                op, name, self, other
            )
            impls[f"{name}_.{ov}"] = lambda self, other, op=op, name=name: _modulo_binary(
                op, name, self, other, out=self
            )
            impls[f"{name}.{ov}_out"] = lambda self, other, *, out, op=op, name=name: (
                _modulo_binary(op, name, self, other, out=out)
            )
    for name, op in _COMPARISON_OPS.items():
        for overload in ("Tensor", "Scalar"):
            impls[f"{name}.{overload}"] = lambda self, other, op=op: binary(op, self, other)
            impls[f"{name}.{overload}_out"] = lambda self, other, *, out, op=op: binary(
                op, self, other, out=out
            )
    impls.update(
        {
            "round.decimals": _round_decimals,
            "atan2": lambda self, other: binary(_OP.ATAN2, self, other),
            "atan2_": lambda self, other: binary(_OP.ATAN2, self, other, out=self),
            "atan2.out": lambda self, other, *, out: binary(_OP.ATAN2, self, other, out=out),
            "logical_not": lambda self: unary(_OP.LOGICAL_NOT, self, dtype=torch.bool),
            "logical_not.out": lambda self, *, out: unary(_OP.LOGICAL_NOT, self, out=out),
            "bitwise_not": _bitwise_not,
            "bitwise_not_": lambda self: _bitwise_not(self, out=self),
            "bitwise_not.out": lambda self, *, out: _bitwise_not(self, out=out),
            "argmax": lambda self, dim=None, keepdim=False: arg_reduce(
                _OP.ARGMAX, self, dim, keepdim
            ),
            "argmin": lambda self, dim=None, keepdim=False: arg_reduce(
                _OP.ARGMIN, self, dim, keepdim
            ),
            "max": lambda self: reduce(_OP.AMAX, self, None),
            "min": lambda self: reduce(_OP.AMIN, self, None),
            "max.dim": lambda self, dim, keepdim=False: (
                reduce(_OP.AMAX, self, [dim], keepdim=keepdim),
                arg_reduce(_OP.ARGMAX, self, dim, keepdim),
            ),
            "min.dim": lambda self, dim, keepdim=False: (
                reduce(_OP.AMIN, self, [dim], keepdim=keepdim),
                arg_reduce(_OP.ARGMIN, self, dim, keepdim),
            ),
            "prod": lambda self, *, dtype=None: reduce(
                AmdReduceOperation.PROD, self, None, dtype=_widened_prod(dtype)
            ),
            "prod.dim_int": lambda self, dim, keepdim=False, *, dtype=None: reduce(
                AmdReduceOperation.PROD,
                self,
                [dim],
                keepdim=keepdim,
                dtype=_widened_prod(dtype),
            ),
            "prod.int_out": _prod_int_out,
            "var.correction": var,
            "var_mean.correction": var_mean,
            "uniform_": uniform_,
            "native_dropout": native_dropout,
            "native_dropout_backward": native_dropout_backward,
            "pow.Tensor_Scalar": _pow_scalar,
            "pow.Tensor_Scalar_out": lambda self, exponent, *, out: _pow_scalar(
                self, exponent, out=out
            ),
            "pow.Tensor_Tensor": lambda self, exponent: binary(_OP.POW, self, exponent),
            "pow.Scalar": _pow_scalar_base,
            "pow.Scalar_out": lambda self, exponent, *, out: _pow_scalar_base(
                self, exponent, out=out
            ),
            "div.Tensor": lambda self, other: binary(_OP.DIV, self, other),
            "div_.Tensor": lambda self, other: binary(_OP.DIV, self, other, out=self),
            "div_.Scalar": lambda self, other: binary(_OP.DIV, self, other, out=self),
            "div.out": lambda self, other, *, out: binary(_OP.DIV, self, other, out=out),
            "div.Tensor_mode": _div_mode,
            "div_.Tensor_mode": lambda self, other, *, rounding_mode=None: _div_mode(
                self, other, rounding_mode=rounding_mode, out=self
            ),
            "div.out_mode": lambda self, other, *, rounding_mode=None, out: _div_mode(
                self, other, rounding_mode=rounding_mode, out=out
            ),
            "div.Scalar_mode": _div_mode,
            "div_.Scalar_mode": lambda self, other, *, rounding_mode=None: _div_mode(
                self, other, rounding_mode=rounding_mode, out=self
            ),
            "add.out": lambda self, other, *, alpha=1, out: binary(
                _OP.ADD, self, other, alpha=alpha, out=out
            ),
            "sub.out": lambda self, other, *, alpha=1, out: binary(
                _OP.SUB, self, other, alpha=alpha, out=out
            ),
            "mul.out": lambda self, other, *, out: binary(_OP.MUL, self, other, out=out),
            "where.self": where,
            "cat": cat,
            "cat.out": lambda tensors, dim=0, *, out: cat(tensors, dim, out=out),
            "where.self_out": lambda condition, self, other, *, out: where(
                condition, self, other, out=out
            ),
            "masked_fill_.Scalar": lambda self, mask, value: where(mask, value, self, out=self),
            "masked_fill_.Tensor": lambda self, mask, value: where(mask, value, self, out=self),
            "amax": lambda self, dim=(), keepdim=False: reduce(
                _OP.AMAX, self, dim, keepdim=keepdim
            ),
            "amin": lambda self, dim=(), keepdim=False: reduce(
                _OP.AMIN, self, dim, keepdim=keepdim
            ),
            "bmm": bmm,
            "bmm.dtype": _unsupported_out_dtype,
            "mm.dtype": _unsupported_out_dtype,
            "gather": gather,
            "index_select": index_select,
            "scatter.value": scatter_value,
            "scatter_.value": lambda self, dim, index, value: scatter_value(
                self, dim, index, value, out=self
            ),
            "scatter.value_out": lambda self, dim, index, value, *, out: copy_into(
                out, scatter_value(self, dim, index, value)
            ),
            "_local_scalar_dense": local_scalar_dense,
            "arange": arange,
            "arange.start": arange,
            "arange.start_step": arange,
            "arange.start_out": lambda start, end, step=1, *, out: arange(
                start, end, step, out=out
            ),
        }
    )
    return impls


def _rounding_unary(
    op: AmdGenericOperation,
    name: str,
    self: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if self.dtype is torch.bool:
        msg = f"chestnut {name} is not implemented for bool tensors"
        raise NotImplementedError(msg)
    return unary(op, self, out=out)


def _round_decimals(self: torch.Tensor, *, decimals: int) -> torch.Tensor:
    if decimals != 0:
        msg = f"chestnut round supports only decimals=0, got {decimals}"
        raise NotImplementedError(msg)
    return _rounding_unary(_OP.ROUND, "round", self)


def _widened_prod(dtype: torch.dtype | None) -> torch.dtype | None:
    if dtype is None:
        return None
    if dtype not in RUNTIME_DTYPES:
        msg = f"chestnut prod does not support dtype {dtype}"
        raise NotImplementedError(msg)
    return dtype


def _prod_int_out(
    self: torch.Tensor,
    dim: int,
    keepdim: bool = False,
    *,
    dtype: torch.dtype | None = None,
    out: torch.Tensor,
) -> torch.Tensor:
    target_dtype = out.dtype if dtype is None else dtype
    if target_dtype != out.dtype:
        msg = f"Expected out tensor to have dtype {target_dtype}, but got {out.dtype} instead"
        raise RuntimeError(msg)
    result = reduce(
        AmdReduceOperation.PROD,
        self,
        [dim],
        keepdim=keepdim,
        dtype=_widened_prod(target_dtype),
    )
    return copy_into(out, result)


def _bitwise_not(self: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
    if self.dtype.is_floating_point:
        msg = f"chestnut bitwise_not does not support floating dtype {self.dtype}"
        raise NotImplementedError(msg)
    return unary(_OP.BITWISE_NOT, self, out=out)


def _bitwise_binary(
    op: AmdGenericOperation,
    name: str,
    self: object,
    other: object,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    computed = promoted_binary_dtype(self, other)
    if computed.is_floating_point:
        msg = f"chestnut {name} does not support floating dtype {computed}"
        raise NotImplementedError(msg)
    return binary(op, self, other, out=out)


def _shift_binary(
    op: AmdGenericOperation,
    name: str,
    self: object,
    other: object,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    computed = promoted_binary_dtype(self, other)
    if computed.is_floating_point or computed is torch.bool:
        msg = f"chestnut {name} does not support dtype {computed}"
        raise NotImplementedError(msg)
    if isinstance(self, torch.Tensor) and self.dtype is torch.bool:
        self = self.to(computed)
    if isinstance(other, torch.Tensor) and other.dtype is torch.bool:
        other = other.to(computed)
    if out is not None and out.dtype is torch.bool:
        msg = f"chestnut {name} output must not be bool"
        raise RuntimeError(msg)
    return binary(op, self, other, out=out)


def _modulo_binary(
    op: AmdGenericOperation,
    name: str,
    self: torch.Tensor,
    other: object,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    computed = (
        torch.result_type(self, other)
        if isinstance(other, torch.Tensor)
        else torch.result_type(self, scalar_value(other))
    )
    if computed is torch.bool:
        msg = f"chestnut {name} is not implemented for bool tensors"
        raise NotImplementedError(msg)
    if not computed.is_floating_point and is_host_scalar(other) and int(scalar_value(other)) == 0:
        msg = "integer modulo by zero"
        raise ZeroDivisionError(msg)
    return binary(op, self, other, out=out)


def _pow_scalar(
    self: torch.Tensor, exponent: object, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    value = scalar_value(exponent)
    if not self.dtype.is_floating_point:
        msg = f"chestnut pow supports floating tensors only, got {self.dtype}"
        raise NotImplementedError(msg)
    return unary(_OP.POW_SCALAR, self, out=out, scalar=float(value))


def _pow_scalar_base(
    self: object, exponent: torch.Tensor, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    if not torch.result_type(scalar_value(self), exponent).is_floating_point:
        msg = f"chestnut pow(scalar, tensor) supports floating results only, got {exponent.dtype}"
        raise NotImplementedError(msg)
    return binary(_OP.POW, self, exponent, out=out)


def _div_mode(
    self: torch.Tensor,
    other: object,
    *,
    rounding_mode: str | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if rounding_mode is None:
        return binary(_OP.DIV, self, other, out=out)
    if rounding_mode not in {"trunc", "floor"}:
        msg = f"chestnut div does not support rounding_mode={rounding_mode!r}"
        raise NotImplementedError(msg)
    computed = (
        torch.result_type(self, other)
        if isinstance(other, torch.Tensor)
        else torch.result_type(self, scalar_value(other))
    )
    if computed is torch.bool:
        msg = f"chestnut div(rounding_mode={rounding_mode!r}) does not support bool tensors"
        raise NotImplementedError(msg)
    if not computed.is_floating_point and is_host_scalar(other) and int(scalar_value(other)) == 0:
        msg = "integer division or modulo by zero"
        raise ZeroDivisionError(msg)
    op = _OP.DIV_TRUNC if rounding_mode == "trunc" else _OP.DIV_FLOOR
    return binary(op, self, other, out=out)


_library: torch.library.Library | None = None


def register() -> None:
    global _library  # noqa: PLW0603 - registration must outlive this call
    if _library is not None:
        return
    library = torch.library.Library("aten", "IMPL")
    for name, kernel in _impls().items():
        library.impl(name, labelled(name, kernel), "PrivateUse1")
    _library = library
