import math
import struct
from typing import TYPE_CHECKING

import torch

from chestnut_py._generic import (
    arange,
    binary,
    bmm,
    checked_index,
    copy_,
    copy_into,
    gather_rows,
    index_select,
    int_index_put,
    reduce,
    single_index,
    unary,
    where,
    wmma_matmul,
)
from chestnut_py._op_common import (
    REDUCED_FLOATS,
    RUNTIME_DTYPES,
    byte_range,
    context_for,
    dtype_to_runtime,
    fill_,
    labelled,
    scalar_value,
)
from chestnut_runtime import (
    AMD_GENERIC_MAX_RANK,
    AMD_SCATTER_MAX_RANK,
    AMD_SORT_BLOCK_ELEMENTS,
    AmdCompactOperation,
    AmdCompactSpec,
    AmdConvLayoutSpec,
    AmdElementwiseDType,
    AmdGenericOperand,
    AmdGenericOperation,
    AmdIm2ColOperation,
    AmdIm2ColSpec,
    AmdPool2dSpec,
    AmdScanOperation,
    AmdScanSpec,
    AmdScatterOperation,
    AmdScatterSpec,
    AmdSortOperation,
    AmdSortSpec,
    avg_pool2d_output_size,
    coalesce_sort_spec,
    conv2d_output_size,
    plan_scan_dispatches,
    plan_scan_workspace,
    plan_sort_passes,
    scatter_workspace_sizes,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

_OP = AmdGenericOperation
_CONV_DTYPES = frozenset({torch.float32, torch.bfloat16, torch.float16})
_RANK_2D = 2
_RANK_3D = 3
_RANK_4D = 4
_L2_NORM = 2.0
_GUMBEL_EPS = 2.0**-24
_SCATTER_REDUCE_MODES: dict[str, AmdScatterOperation] = {
    "sum": AmdScatterOperation.REDUCE_SUM,
    "prod": AmdScatterOperation.REDUCE_PROD,
    "mean": AmdScatterOperation.REDUCE_MEAN,
    "amax": AmdScatterOperation.REDUCE_AMAX,
    "amin": AmdScatterOperation.REDUCE_AMIN,
}
_LEGACY_SCATTER_MODES: dict[str, AmdScatterOperation] = {
    "add": AmdScatterOperation.REDUCE_SUM,
    "multiply": AmdScatterOperation.REDUCE_PROD,
}


def _check_dim(rank: int, dim: int) -> int:
    bound = max(rank, 1)
    if not -bound <= dim < bound:
        msg = (
            f"Dimension out of range (expected to be in range of [{-bound}, {bound - 1}], "
            f"but got {dim})"
        )
        raise IndexError(msg)
    return dim % bound


def _positive_strides(tensor: torch.Tensor) -> torch.Tensor:
    if any(stride < 0 for stride in tensor.stride()):
        return tensor.contiguous()
    return tensor


def _non_aliasing(tensor: torch.Tensor) -> bool:
    if tensor.numel() <= 1:
        return True
    dims = sorted(
        (stride, size)
        for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
        if size > 1
    )
    if any(stride <= 0 for stride, _ in dims):
        return False
    span = 1
    for stride, size in dims:
        if stride < span:
            return False
        span = stride * (size - 1) + span
    return True


def _refuse_data_dependent_capture(tensor: torch.Tensor, name: str) -> None:
    context_for(tensor).refuse_in_capture(name)


def _scan_target_dtype(
    self: torch.Tensor, dtype: torch.dtype | None, out: torch.Tensor | None
) -> torch.dtype:
    if dtype is not None and dtype not in RUNTIME_DTYPES:
        msg = f"chestnut scan does not support dtype {dtype}"
        raise NotImplementedError(msg)
    if out is not None and dtype is not None and out.dtype != dtype:
        msg = f"Expected out tensor to have dtype {dtype}, but got {out.dtype} instead"
        raise RuntimeError(msg)
    if dtype is not None:
        target_dtype = dtype
    elif out is not None:
        target_dtype = out.dtype
    else:
        target_dtype = torch.int64 if not self.dtype.is_floating_point else self.dtype
    if target_dtype not in RUNTIME_DTYPES:
        msg = f"chestnut scan does not support output dtype {target_dtype}"
        raise NotImplementedError(msg)
    return target_dtype


def _scan(
    scan_op: AmdScanOperation,
    self: torch.Tensor,
    dim: int,
    *,
    dtype: torch.dtype | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    dim = _check_dim(self.dim(), dim)
    dtype_to_runtime(self)
    target_dtype = _scan_target_dtype(self, dtype, out)

    if self.dim() == 0:
        result = unary(_OP.COPY, self, dtype=target_dtype)
        return result if out is None else copy_into(out, result)
    if self.numel() == 0:
        result = torch.empty(self.shape, dtype=target_dtype, device=self.device)
        return result if out is None else copy_into(out, result)

    src = _positive_strides(self)
    direct_out = False
    if (
        out is not None
        and out.shape == src.shape
        and out.dtype == target_dtype
        and _non_aliasing(out)
    ):
        (o0, o1), (s0, s1) = byte_range(out), byte_range(src)
        overlaps = (
            out.untyped_storage().data_ptr() == src.untyped_storage().data_ptr()
            and o0 < s1
            and s0 < o1
        )
        exact_in_place = (
            out.data_ptr() == src.data_ptr()
            and out.dtype == src.dtype
            and out.stride() == src.stride()
        )
        direct_out = (not overlaps) or exact_in_place

    target = (
        out
        if (out is not None and direct_out)
        else torch.empty(src.shape, dtype=target_dtype, device=src.device)
    )
    outer_sizes = (*src.shape[:dim], *src.shape[dim + 1 :])
    in_strides = (*src.stride()[:dim], *src.stride()[dim + 1 :])
    out_strides = (*target.stride()[:dim], *target.stride()[dim + 1 :])
    spec = AmdScanSpec(
        operation=scan_op,
        sizes=outer_sizes,
        output=AmdGenericOperand(target.data_ptr(), dtype_to_runtime(target), out_strides),
        source=AmdGenericOperand(src.data_ptr(), dtype_to_runtime(src), in_strides),
        scan_extent=src.size(dim),
        out_scan_stride=target.stride(dim),
        in_scan_stride=src.stride(dim),
    )
    workspace = plan_scan_workspace(spec)
    scratch = (
        torch.empty((workspace.total_bytes + 16,), dtype=torch.uint8, device=src.device)
        if workspace.total_bytes > 0
        else None
    )
    ctx = context_for(target)
    for step_spec in plan_scan_dispatches(spec, 0 if scratch is None else scratch.data_ptr()):
        ctx.run_amd_scan(step_spec)
    if out is not None and not direct_out:
        return copy_into(out, target)
    return target


def cumsum(
    self: torch.Tensor,
    dim: int,
    *,
    dtype: torch.dtype | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    return _scan(AmdScanOperation.CUMSUM, self, dim, dtype=dtype, out=out)


def cumprod(
    self: torch.Tensor,
    dim: int,
    *,
    dtype: torch.dtype | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    return _scan(AmdScanOperation.CUMPROD, self, dim, dtype=dtype, out=out)


def nonzero(self: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
    dtype_to_runtime(self)
    _refuse_data_dependent_capture(self, "nonzero")
    if self.dim() > AMD_GENERIC_MAX_RANK:
        msg = f"chestnut nonzero supports rank <= {AMD_GENERIC_MAX_RANK}, got {self.dim()}"
        raise NotImplementedError(msg)
    if self.dim() == 0:
        is_nz = bool(binary(_OP.NE, self, 0).item())
        result = torch.empty((1 if is_nz else 0, 0), dtype=torch.int64, device=self.device)
        return result if out is None else copy_into(out, result)
    if self.numel() == 0:
        result = torch.empty((0, self.dim()), dtype=torch.int64, device=self.device)
        return result if out is None else copy_into(out, result)

    src = _positive_strides(self)
    flags = binary(_OP.NE, src, 0).contiguous()
    prefix = cumsum(flags.reshape(-1), 0, dtype=torch.int64)
    ctx = context_for(prefix)
    last_va = prefix.data_ptr() + (prefix.numel() - 1) * 8
    (count,) = struct.unpack("<q", ctx.read_va(last_va, 8))
    result = torch.empty((count, src.dim()), dtype=torch.int64, device=src.device)
    if count > 0:
        spec = AmdCompactSpec(
            operation=AmdCompactOperation.NONZERO_INDICES,
            sizes=tuple(src.shape),
            out_va=result.data_ptr(),
            out_dtype=AmdElementwiseDType.INT64,
            source=AmdGenericOperand(src.data_ptr(), dtype_to_runtime(src), tuple(src.stride())),
            prefix_va=prefix.data_ptr(),
            max_rows=count,
        )
        ctx.run_amd_compact(spec)
    return result if out is None else copy_into(out, result)


def masked_select(
    self: torch.Tensor, mask: torch.Tensor, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    if mask.dtype is not torch.bool:
        msg = f"masked_select: expected BoolTensor for mask, got {mask.dtype}"
        raise RuntimeError(msg)
    dtype_to_runtime(self)
    mask_dev = mask if mask.device.type == "chestnut" else mask.to(self.device)
    _refuse_data_dependent_capture(self, "masked_select")
    sizes = torch.broadcast_shapes(self.shape, mask_dev.shape)
    if len(sizes) > AMD_GENERIC_MAX_RANK:
        msg = f"chestnut masked_select supports rank <= {AMD_GENERIC_MAX_RANK}, got {len(sizes)}"
        raise NotImplementedError(msg)
    if len(sizes) == 0:
        take = bool(mask_dev.item())
        result = (
            self.reshape(1).clone()
            if take
            else torch.empty((0,), dtype=self.dtype, device=self.device)
        )
        return result if out is None else copy_into(out, result)

    src_view = _positive_strides(self).expand(sizes)
    mask_view = mask_dev.expand(sizes).contiguous()
    if mask_view.numel() == 0:
        result = torch.empty((0,), dtype=self.dtype, device=self.device)
        return result if out is None else copy_into(out, result)

    prefix = cumsum(mask_view.reshape(-1), 0, dtype=torch.int64)
    ctx = context_for(prefix)
    last_va = prefix.data_ptr() + (prefix.numel() - 1) * 8
    (count,) = struct.unpack("<q", ctx.read_va(last_va, 8))
    result = torch.empty((count,), dtype=self.dtype, device=self.device)
    if count > 0:
        spec = AmdCompactSpec(
            operation=AmdCompactOperation.COMPACT_VALUES,
            sizes=tuple(sizes),
            out_va=result.data_ptr(),
            out_dtype=dtype_to_runtime(self),
            source=AmdGenericOperand(
                src_view.data_ptr(), dtype_to_runtime(self), tuple(src_view.stride())
            ),
            prefix_va=prefix.data_ptr(),
            mask=AmdGenericOperand(
                mask_view.data_ptr(), AmdElementwiseDType.BOOL, tuple(mask_view.stride())
            ),
            max_rows=count,
        )
        ctx.run_amd_compact(spec)
    return result if out is None else copy_into(out, result)


def _flag_short_source(count: torch.Tensor, available: int) -> None:
    # Record into the graph's error word (checked on sync), as captured index checks do:
    # count - available is positive exactly when the source is too short.
    context = context_for(count)
    if context.is_capturing():
        word = context.capture_error_word()
        if not isinstance(word, torch.Tensor):
            word = torch.zeros(1, dtype=torch.int64, device=count.device)
            context.set_capture_error_word(word.data_ptr(), word)
        binary(_OP.MAXIMUM, word, binary(_OP.SUB, count, available), out=word)
        return
    (needed,) = struct.unpack("<q", context.read_va(count.data_ptr(), 8))
    if needed > available:
        msg = "Number of elements of source < number of ones in mask"
        raise RuntimeError(msg)


def masked_scatter_(self: torch.Tensor, mask: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    if mask.dtype is not torch.bool:
        msg = f"masked_scatter_ only supports boolean masks, but got mask with dtype {mask.dtype}"
        raise RuntimeError(msg)
    if source.dtype != self.dtype:
        msg = (
            "masked_scatter: expected self and source to have same dtypes but got "
            f"{self.dtype} and {source.dtype}"
        )
        raise RuntimeError(msg)
    dtype_to_runtime(self)
    if self.dim() > AMD_GENERIC_MAX_RANK:
        msg = f"chestnut masked_scatter supports rank <= {AMD_GENERIC_MAX_RANK}, got {self.dim()}"
        raise NotImplementedError(msg)
    mask_view = mask.to(self.device).expand(self.shape)
    if self.numel() == 0:
        return self
    # Each true position takes source element (prefix sum - 1), in row-major order of self.
    prefix = cumsum(mask_view.contiguous().reshape(-1), 0, dtype=torch.int64)
    available = source.numel()
    _flag_short_source(prefix[-1], available)
    if available == 0:
        return self
    position = binary(_OP.MAXIMUM, binary(_OP.SUB, prefix, 1), 0)
    # A short source fails at the check above; the clamp keeps the read in bounds meanwhile.
    position = binary(_OP.MINIMUM, position, available - 1, out=position)
    flat_source = source.to(self.device).reshape(-1)
    picked = gather_rows(flat_source, 0, position, (position.numel(),)).view(self.shape)
    return where(mask_view, picked, self, out=self)


def masked_scatter(self: torch.Tensor, mask: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    sizes = torch.broadcast_shapes(self.shape, mask.shape)
    result = torch.empty(sizes, dtype=self.dtype, device=self.device)
    copy_(result, self)
    return masked_scatter_(result, mask, source)


def bool_index(self: torch.Tensor, dim: int, mask: torch.Tensor) -> torch.Tensor:
    mask_dev = mask if mask.device.type == "chestnut" else mask.to(self.device)
    if mask_dev.dim() == 0:
        msg = "chestnut boolean indexing requires a 1-D or higher-rank mask"
        raise NotImplementedError(msg)
    if dim + mask_dev.dim() > self.dim() or tuple(self.shape[dim : dim + mask_dev.dim()]) != tuple(
        mask_dev.shape
    ):
        msg = (
            f"The shape of the mask {list(mask_dev.shape)} at index {dim} does not match "
            f"the shape of the indexed tensor {list(self.shape)}"
        )
        raise IndexError(msg)
    if dim == 0 and mask_dev.shape == self.shape:
        return masked_select(self, mask_dev)
    if mask_dev.dim() == 1:
        idx = nonzero(mask_dev).squeeze(-1)
        return index_select(self, dim, idx)
    flat = self.flatten(dim, dim + mask_dev.dim() - 1)
    idx = nonzero(mask_dev.reshape(-1)).squeeze(-1)
    return index_select(flat, dim, idx)


def bool_index_put(  # noqa: PLR0913 - mirrors index_put signature
    self: torch.Tensor,
    dim: int,
    mask: torch.Tensor,
    values: torch.Tensor,
    accumulate: bool = False,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    mask_dev = mask if mask.device.type == "chestnut" else mask.to(self.device)
    if dim != 0 or mask_dev.dim() == 0 or mask_dev.dim() > self.dim():
        msg = "chestnut boolean index_put supports a leading boolean mask only"
        raise NotImplementedError(msg)
    if tuple(self.shape[: mask_dev.dim()]) != tuple(mask_dev.shape):
        msg = (
            f"The shape of the mask {list(mask_dev.shape)} at index 0 does not match "
            f"the shape of the indexed tensor {list(self.shape)}"
        )
        raise IndexError(msg)
    if not accumulate and mask_dev.shape == self.shape and values.numel() == 1:
        output = torch.empty_like(self) if out is None else out
        return where(mask_dev, values, self, out=output)
    idx = nonzero(mask_dev.reshape(-1)).squeeze(-1)
    if mask_dev.dim() == 1:
        return index_put(self, [idx], values, accumulate, out=out)
    target = torch.empty_like(self) if out is None else out
    if target is not self:
        copy_(target, self)
    flat_view = target.reshape(-1, *self.shape[mask_dev.dim() :])
    index_put(flat_view, [idx], values, accumulate, out=flat_view)
    return target


def index(self: torch.Tensor, indices: "Sequence[torch.Tensor | None]") -> torch.Tensor:
    dim, index_tensor = single_index(self, indices)
    if index_tensor.dtype is torch.bool:
        return bool_index(self, dim, index_tensor)
    index_tensor = checked_index(index_tensor.to(self.device), self.size(dim), wrap=True)
    return gather_rows(self, dim, index_tensor, tuple(index_tensor.shape))


def index_put(
    self: torch.Tensor,
    indices: "Sequence[torch.Tensor | None]",
    values: torch.Tensor,
    accumulate: bool = False,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    dim, index_tensor = single_index(self, indices)
    if index_tensor.dtype is torch.bool:
        return bool_index_put(self, dim, index_tensor, values, accumulate, out=out)
    return int_index_put(self, dim, index_tensor, values, accumulate, out=out)


def _run_sort_core(
    self: torch.Tensor,
    dim: int,
    *,
    descending: bool,
    k: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    dtype_to_runtime(self)
    dim_checked = _check_dim(self.dim(), dim)
    if self.dim() == 0:
        extent = 1
        out_k = 1 if k is None else k
        if not 0 <= out_k <= extent:
            msg = "selected index k out of range"
            raise RuntimeError(msg)
        if out_k == 0:
            return (
                torch.empty((0,), dtype=self.dtype, device=self.device),
                torch.empty((0,), dtype=torch.int64, device=self.device),
            )
        return self.clone(), fill_(torch.empty((), dtype=torch.int64, device=self.device), 0)

    extent = self.size(dim_checked)
    out_k = extent if k is None else k
    if not 0 <= out_k <= extent:
        msg = "selected index k out of range"
        raise RuntimeError(msg)

    out_shape = (*self.shape[:dim_checked], out_k, *self.shape[dim_checked + 1 :])
    values = torch.empty(out_shape, dtype=self.dtype, device=self.device)
    indices = torch.empty(out_shape, dtype=torch.int64, device=self.device)
    if values.numel() == 0:
        return values, indices

    src = _positive_strides(self)
    outer_sizes = (*src.shape[:dim_checked], *src.shape[dim_checked + 1 :])
    src_op = AmdGenericOperand(
        src.data_ptr(),
        dtype_to_runtime(src),
        (*src.stride()[:dim_checked], *src.stride()[dim_checked + 1 :]),
    )
    val_op = AmdGenericOperand(
        values.data_ptr(),
        dtype_to_runtime(values),
        (*values.stride()[:dim_checked], *values.stride()[dim_checked + 1 :]),
    )
    idx_op = AmdGenericOperand(
        indices.data_ptr(),
        AmdElementwiseDType.INT64,
        (*indices.stride()[:dim_checked], *indices.stride()[dim_checked + 1 :]),
    )

    ctx = context_for(values)
    if extent <= AMD_SORT_BLOCK_ELEMENTS:
        lds_spec = AmdSortSpec(
            AmdSortOperation.SORT_LDS,
            outer_sizes,
            src_op,
            extent,
            src.stride(dim_checked),
            descending=descending,
            out_values=val_op,
            out_val_sort_stride=values.stride(dim_checked),
            out_indices=idx_op,
            out_idx_sort_stride=indices.stride(dim_checked),
            output_k=out_k,
        )
        ctx.run_amd_sort(lds_spec)
        return values, indices

    probe = coalesce_sort_spec(
        AmdSortSpec(
            AmdSortOperation.SORT_SCATTER_OUT,
            outer_sizes,
            src_op,
            extent,
            src.stride(dim_checked),
            descending=descending,
            out_values=val_op,
            out_val_sort_stride=values.stride(dim_checked),
            out_indices=idx_op,
            out_idx_sort_stride=indices.stride(dim_checked),
            output_k=out_k,
            keys_src_va=values.data_ptr(),
            idx_src_va=indices.data_ptr(),
        )
    )
    temp_elems = probe.outer_elements * extent
    keys_a = torch.empty((temp_elems,), dtype=src.dtype, device=src.device)
    idx_a = torch.empty((temp_elems,), dtype=torch.int64, device=src.device)
    passes = plan_sort_passes(extent)
    keys_b = torch.empty((temp_elems,), dtype=src.dtype, device=src.device) if passes else None
    idx_b = torch.empty((temp_elems,), dtype=torch.int64, device=src.device) if passes else None

    ctx.run_amd_sort(
        AmdSortSpec(
            AmdSortOperation.SORT_BLOCK_INIT,
            probe.sizes,
            probe.source,
            extent,
            src.stride(dim_checked),
            descending=descending,
            keys_dst_va=keys_a.data_ptr(),
            idx_dst_va=idx_a.data_ptr(),
        )
    )
    cur_k, cur_i = keys_a, idx_a
    nxt_k, nxt_i = keys_b, idx_b
    for run_width in passes:
        if nxt_k is None or nxt_i is None:
            msg = "multi-pass sort missing ping-pong scratch buffer"
            raise RuntimeError(msg)
        ctx.run_amd_sort(
            AmdSortSpec(
                AmdSortOperation.SORT_MERGE_PASS,
                probe.sizes,
                probe.source,
                extent,
                src.stride(dim_checked),
                descending=descending,
                run_width=run_width,
                keys_src_va=cur_k.data_ptr(),
                idx_src_va=cur_i.data_ptr(),
                keys_dst_va=nxt_k.data_ptr(),
                idx_dst_va=nxt_i.data_ptr(),
            )
        )
        cur_k, nxt_k = nxt_k, cur_k
        cur_i, nxt_i = nxt_i, cur_i

    ctx.run_amd_sort(
        AmdSortSpec(
            AmdSortOperation.SORT_SCATTER_OUT,
            probe.sizes,
            probe.source,
            extent,
            src.stride(dim_checked),
            descending=descending,
            out_values=probe.out_values,
            out_val_sort_stride=values.stride(dim_checked),
            out_indices=probe.out_indices,
            out_idx_sort_stride=indices.stride(dim_checked),
            output_k=out_k,
            keys_src_va=cur_k.data_ptr(),
            idx_src_va=cur_i.data_ptr(),
        )
    )
    return values, indices


def sort(  # noqa: PLR0913 - ATen sort/sort.values_stable schema
    self: torch.Tensor,
    dim: int = -1,
    descending: bool = False,
    *,
    stable: bool | None = None,
    values: torch.Tensor | None = None,
    indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    del stable
    res_val, res_idx = _run_sort_core(self, dim, descending=descending)
    if values is not None and indices is not None:
        return copy_into(values, res_val), copy_into(indices, res_idx)
    return res_val, res_idx


def flip(self: torch.Tensor, dims: "Sequence[int]") -> torch.Tensor:
    dtype_to_runtime(self)
    if self.dim() == 0:
        for d in dims:
            _check_dim(0, int(d))
        if len(dims) != len({int(d) % 1 for d in dims}):
            msg = "dim appears multiple times in the list of dims"
            raise RuntimeError(msg)
        return self.clone()
    wrapped: list[int] = []
    for d in dims:
        w = _check_dim(self.dim(), int(d))
        if w in wrapped:
            msg = f"dim {d} appears multiple times in the list of dims"
            raise RuntimeError(msg)
        wrapped.append(w)
    if self.numel() == 0 or not wrapped:
        return self.clone()
    cur = self
    changed = False
    for w in wrapped:
        sz = cur.size(w)
        if sz > 1:
            rev_idx = arange(sz - 1, -1, -1, dtype=torch.int64, device=self.device)
            cur = index_select(cur, w, rev_idx)
            changed = True
    return cur if changed else self.clone()


def topk(
    self: torch.Tensor,
    k: int,
    dim: int = -1,
    largest: bool = True,
    sorted_: bool = True,  # noqa: ARG001 - always sorted
) -> tuple[torch.Tensor, torch.Tensor]:
    if self.dtype is torch.bool:
        msg = "topk does not support bool dtypes"
        raise NotImplementedError(msg)
    return _run_sort_core(self, dim, descending=largest, k=k)


def _topk_out(  # noqa: PLR0913 - ATen out-variant schema
    self: torch.Tensor,
    k: int,
    dim: int = -1,
    largest: bool = True,
    sorted_: bool = True,
    *,
    values: torch.Tensor,
    indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    result_values, result_indices = topk(self, k, dim, largest, sorted_)
    return copy_into(values, result_values), copy_into(indices, result_indices)


def _check_distribution(probs: torch.Tensor, without_replacement: int | None) -> None:
    finite = probs.abs() < float("inf")
    bad = torch.logical_or(probs < 0, finite.logical_not()).any()
    empty = (probs.sum(-1) <= 0).any()
    flags = [bad, empty]
    if without_replacement is not None:
        flags.append(((probs > 0).sum(-1) < without_replacement).any())
    found = torch.stack(flags).cpu().tolist()
    if found[0]:
        msg = "probability tensor contains either `inf`, `nan` or element < 0"
        raise RuntimeError(msg)
    if found[1]:
        msg = "invalid multinomial distribution (sum of probabilities <= 0)"
        raise RuntimeError(msg)
    if without_replacement is not None and found[2]:
        msg = (
            "invalid multinomial distribution (with replacement=False, "
            "not enough non-negative category to sample)"
        )
        raise RuntimeError(msg)


def multinomial(
    self: torch.Tensor,
    num_samples: int,
    replacement: bool = False,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    if self.dim() not in {1, 2}:
        msg = "prob_dist must be 1 or 2 dim"
        raise RuntimeError(msg)
    if not self.is_floating_point():
        msg = "multinomial only supports floating-point dtypes for input"
        raise RuntimeError(msg)
    categories = self.size(-1)
    if num_samples <= 0:
        msg = "cannot sample n_sample <= 0 samples"
        raise RuntimeError(msg)
    if not replacement and num_samples > categories:
        msg = "cannot sample n_sample > prob_dist.size(-1) samples without replacement"
        raise RuntimeError(msg)
    probs = self.reshape(-1, categories)
    _check_distribution(probs, None if replacement else num_samples)
    if num_samples == 1:
        replacement = True
    draws = num_samples if replacement else 1
    noise = torch.empty((probs.size(0), draws, categories), device=self.device)
    noise.uniform_(_GUMBEL_EPS, 1.0 - _GUMBEL_EPS, generator=generator)
    # Gumbel-max trick: argmax/topk of (log p - log(-log U)) draws with/without replacement.
    scores = probs.float().log().unsqueeze(1) - noise.log().neg().log()
    samples = scores.argmax(-1) if replacement else topk(scores.squeeze(1), num_samples)[1]
    return samples.reshape((*self.shape[:-1], num_samples))


def copy_functional(
    self: torch.Tensor,
    src: torch.Tensor,
    non_blocking: bool = False,
) -> torch.Tensor:
    out = torch.empty_like(self)
    out.copy_(src, non_blocking=non_blocking)
    return out


def _scatter_common(  # noqa: C901, PLR0912, PLR0913, PLR0915 - unified validation + workspace staging
    op: AmdScatterOperation,
    self: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    src: torch.Tensor,
    *,
    include_self: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    dtype_to_runtime(self)
    if self.dim() == 0:
        _check_dim(0, dim)
        if index.dim() != 0 or src.dim() != 0:
            msg = "scatter expects 0-D index and src for a 0-D self tensor"
            raise RuntimeError(msg)
        idx_1d = index.reshape(1)
        checked_index(idx_1d, 1, wrap=False)
        res_1d = _scatter_common(
            op,
            self.reshape(1),
            0,
            idx_1d,
            src.reshape(1),
            include_self=include_self,
        )
        res_0d = res_1d.reshape(())
        return res_0d if out is None else copy_into(out, res_0d)

    if self.dim() > AMD_SCATTER_MAX_RANK:
        msg = f"chestnut scatter supports rank <= {AMD_SCATTER_MAX_RANK}, got {self.dim()}"
        raise NotImplementedError(msg)
    dim_checked = _check_dim(self.dim(), dim)
    if index.dim() != self.dim() or src.dim() != self.dim():
        msg = (
            f"scatter expects self ({self.dim()}D), index ({index.dim()}D), and src "
            f"({src.dim()}D) to have the same rank"
        )
        raise RuntimeError(msg)
    if src.dtype != self.dtype:
        msg = f"scatter expected src dtype {self.dtype}, got {src.dtype}"
        raise RuntimeError(msg)
    if op is not AmdScatterOperation.SCATTER_SRC and self.dtype in {torch.bool, torch.uint8}:
        msg = f"chestnut {op.value} does not support dtype {self.dtype}"
        raise NotImplementedError(msg)
    for d in range(self.dim()):
        if index.size(d) > src.size(d):
            msg = f"scatter index size {list(index.shape)} exceeds src size {list(src.shape)}"
            raise RuntimeError(msg)
        if d != dim_checked and index.size(d) > self.size(d):
            msg = f"scatter index size {list(index.shape)} exceeds self size {list(self.shape)}"
            raise RuntimeError(msg)

    checked_idx = _positive_strides(checked_index(index, self.size(dim_checked), wrap=False))
    src_view = _positive_strides(src)
    for d in range(self.dim()):
        if src_view.size(d) > checked_idx.size(d):
            src_view = src_view.narrow(d, 0, checked_idx.size(d))

    if out is None:
        target = self.clone()
    elif out is self:
        if not _non_aliasing(self) or any(s < 0 for s in self.stride()):
            msg = "chestnut in-place scatter requires non-overlapping nonnegative output strides"
            raise RuntimeError(msg)
        target = self
    else:
        if out.shape != self.shape or out.dtype != self.dtype:
            msg = (
                f"scatter out tensor {list(out.shape)} {out.dtype} must match "
                f"{list(self.shape)} {self.dtype}"
            )
            raise RuntimeError(msg)
        if not _non_aliasing(out) or any(s < 0 for s in out.stride()):
            msg = "chestnut scatter out requires non-overlapping nonnegative strides"
            raise RuntimeError(msg)
        if src_view.untyped_storage().data_ptr() == out.untyped_storage().data_ptr():
            src_view = src_view.clone()
        if checked_idx.untyped_storage().data_ptr() == out.untyped_storage().data_ptr():
            checked_idx = checked_idx.clone()
        copy_(out, self)
        target = out

    if target.untyped_storage().data_ptr() == src_view.untyped_storage().data_ptr():
        src_view = src_view.clone()

    if checked_idx.numel() == 0 or target.numel() == 0:
        return target

    probe = AmdScatterSpec(
        operation=op,
        dim=dim_checked,
        out_sizes=tuple(target.shape),
        idx_sizes=tuple(checked_idx.shape),
        output=AmdGenericOperand(
            target.data_ptr(), dtype_to_runtime(target), tuple(target.stride())
        ),
        index=AmdGenericOperand(
            checked_idx.data_ptr(), AmdElementwiseDType.INT64, tuple(checked_idx.stride())
        ),
        src=AmdGenericOperand(
            src_view.data_ptr(), dtype_to_runtime(src_view), tuple(src_view.stride())
        ),
        include_self=include_self,
    )
    acc_bytes, count_bytes = scatter_workspace_sizes(probe)
    acc_buf = (
        torch.empty((acc_bytes,), dtype=torch.uint8, device=target.device)
        if acc_bytes > 0
        else None
    )
    cnt_buf = (
        torch.empty((count_bytes,), dtype=torch.uint8, device=target.device)
        if count_bytes > 0
        else None
    )
    spec = AmdScatterSpec(
        operation=op,
        dim=dim_checked,
        out_sizes=probe.out_sizes,
        idx_sizes=probe.idx_sizes,
        output=probe.output,
        index=probe.index,
        src=probe.src,
        include_self=include_self,
        acc_va=0 if acc_buf is None else acc_buf.data_ptr(),
        count_va=0 if cnt_buf is None else cnt_buf.data_ptr(),
    )
    context_for(target).run_amd_scatter(spec)
    return target


def scatter_src(
    self: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    src: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    return _scatter_common(AmdScatterOperation.SCATTER_SRC, self, dim, index, src, out=out)


def scatter_add(
    self: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    src: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    return _scatter_common(AmdScatterOperation.SCATTER_ADD, self, dim, index, src, out=out)


def scatter_reduce_two(  # noqa: PLR0913 - ATen schema
    self: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    src: torch.Tensor,
    reduce_mode: str,
    *,
    include_self: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    op = _SCATTER_REDUCE_MODES.get(reduce_mode)
    if op is None:
        msg = f"scatter_reduce: unsupported reduce mode {reduce_mode!r}"
        raise RuntimeError(msg)
    return _scatter_common(op, self, dim, index, src, include_self=include_self, out=out)


def scatter_legacy_reduce(  # noqa: PLR0913 - ATen schema
    self: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    src_or_val: object,
    *,
    reduce_mode: str,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    op = _LEGACY_SCATTER_MODES.get(reduce_mode)
    if op is None:
        msg = f"scatter: unsupported reduce mode {reduce_mode!r}"
        raise RuntimeError(msg)
    if isinstance(src_or_val, torch.Tensor):
        src_tensor = src_or_val
    else:
        src_tensor = fill_(
            torch.empty(index.shape, dtype=self.dtype, device=self.device),
            scalar_value(src_or_val),
        )
    return _scatter_common(op, self, dim, index, src_tensor, include_self=True, out=out)


def _pair(values: "Sequence[int] | int", name: str, *, allow_zero: bool) -> tuple[int, int]:
    if isinstance(values, int):
        h, w = values, values
    elif len(values) == 1:
        h, w = int(values[0]), int(values[0])
    elif len(values) == _RANK_2D:
        h, w = int(values[0]), int(values[1])
    else:
        msg = f"Chestnut {name} must have 1 or 2 values, got {list(values)}"
        raise RuntimeError(msg)
    ok = (h >= 0 and w >= 0) if allow_zero else (h > 0 and w > 0)
    if not ok:
        msg = f"Chestnut {name} values ({h}, {w}) are out of range"
        raise RuntimeError(msg)
    return h, w


def _triple(values: "Sequence[int] | int", name: str, *, allow_zero: bool) -> tuple[int, int, int]:
    if isinstance(values, int):
        d, h, w = values, values, values
    elif len(values) == 1:
        d = h = w = int(values[0])
    elif len(values) == _RANK_3D:
        d, h, w = int(values[0]), int(values[1]), int(values[2])
    else:
        msg = f"Chestnut {name} must have 1 or 3 values, got {list(values)}"
        raise RuntimeError(msg)
    ok = (d >= 0 and h >= 0 and w >= 0) if allow_zero else (d > 0 and h > 0 and w > 0)
    if not ok:
        msg = f"Chestnut {name} values ({d}, {h}, {w}) are out of range"
        raise RuntimeError(msg)
    return d, h, w


def _batched_conv_gemm(a: torch.Tensor, b: torch.Tensor, *, fp32_out: bool = False) -> torch.Tensor:
    if a.dtype in REDUCED_FLOATS:
        return wmma_matmul(a, b, out_dtype=torch.float32 if fp32_out else None)
    return bmm(a, b)


def convolution(  # noqa: C901, PLR0913, PLR0917 - ATen convolution schema
    input_t: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    stride: "Sequence[int]",
    padding: "Sequence[int]",
    dilation: "Sequence[int]",
    transposed: bool,
    output_padding: "Sequence[int]",
    groups: int,
) -> torch.Tensor:
    if transposed:
        msg = "Chestnut convolution does not support transposed output"
        raise RuntimeError(msg)
    if any(int(v) != 0 for v in output_padding):
        msg = "Chestnut convolution supports only zero output_padding"
        raise RuntimeError(msg)
    if input_t.dim() != _RANK_4D or weight.dim() != _RANK_4D:
        msg = (
            f"Chestnut conv2d supports only 4D NCHW tensors, "
            f"got {input_t.dim()}D and {weight.dim()}D"
        )
        raise RuntimeError(msg)
    if input_t.dtype not in _CONV_DTYPES or weight.dtype != input_t.dtype:
        msg = (
            "Chestnut conv2d supports matching float32, bfloat16, or float16 tensors, "
            f"got {input_t.dtype} and {weight.dtype}"
        )
        raise RuntimeError(msg)
    if bias is not None and (
        bias.dim() != 1 or bias.size(0) != weight.size(0) or bias.dtype != input_t.dtype
    ):
        msg = (
            f"Chestnut conv2d bias must be 1D of length {weight.size(0)} and "
            f"dtype {input_t.dtype}, got {list(bias.shape)} {bias.dtype}"
        )
        raise RuntimeError(msg)
    if groups <= 0 or input_t.size(1) % groups != 0 or weight.size(0) % groups != 0:
        msg = (
            f"Chestnut conv2d invalid groups={groups} for "
            f"C_in={input_t.size(1)}, C_out={weight.size(0)}"
        )
        raise RuntimeError(msg)
    if weight.size(1) * groups != input_t.size(1):
        msg = "Chestnut conv2d input and weight channel counts must match"
        raise RuntimeError(msg)

    sh, sw = _pair(stride, "stride", allow_zero=False)
    ph, pw = _pair(padding, "padding", allow_zero=True)
    dh, dw = _pair(dilation, "dilation", allow_zero=False)
    n, c_in, in_h, in_w = input_t.shape
    c_out, c_in_g, kh, kw = weight.shape
    try:
        out_h, out_w = conv2d_output_size(in_h, in_w, kh, kw, sh, sw, ph, pw, dh, dw)
    except ValueError as exc:
        msg = f"Chestnut conv2d {exc}"
        raise RuntimeError(msg) from None

    output = torch.empty((n, c_out, out_h, out_w), dtype=input_t.dtype, device=input_t.device)
    if output.numel() == 0:
        return output
    if c_in == 0:
        if bias is None:
            return fill_(output, 0)
        return copy_(output, bias.reshape(1, c_out, 1, 1))

    x = _positive_strides(input_t)
    bias_pos = None if bias is None else _positive_strides(bias)
    dt = dtype_to_runtime(x)
    ctx = context_for(output)

    k_col = c_in_g * kh * kw
    l_spatial = n * out_h * out_w
    col = torch.empty((groups, k_col, l_spatial), dtype=x.dtype, device=x.device)
    ctx.run_amd_im2col(
        AmdIm2ColSpec(
            operation=AmdIm2ColOperation.IM2COL,
            dtype=dt,
            in_va=x.data_ptr(),
            out_va=col.data_ptr(),
            batch=n,
            channels=c_in,
            in_h=in_h,
            in_w=in_w,
            kernel_h=kh,
            kernel_w=kw,
            groups=groups,
            stride_h=sh,
            stride_w=sw,
            pad_h=ph,
            pad_w=pw,
            dilation_h=dh,
            dilation_w=dw,
            in_strides=(x.stride(0), x.stride(1), x.stride(2), x.stride(3)),
        )
    )
    w_mat = weight.contiguous().reshape(groups, c_out // groups, k_col)
    use_fp32_accum = x.dtype in REDUCED_FLOATS
    gemm_out = _batched_conv_gemm(w_mat, col, fp32_out=use_fp32_accum)
    ctx.run_amd_im2col(
        AmdConvLayoutSpec(
            operation=AmdIm2ColOperation.GCNL_TO_NCHW,
            dtype=dt,
            in_va=gemm_out.data_ptr(),
            out_va=output.data_ptr(),
            batch=n,
            channels=c_out,
            out_h=out_h,
            out_w=out_w,
            groups=groups,
            bias_va=0 if bias_pos is None else bias_pos.data_ptr(),
            bias_stride=1 if bias_pos is None else bias_pos.stride(0),
            in_dtype=AmdElementwiseDType.FP32 if use_fp32_accum else dt,
        )
    )
    return output


def convolution_backward(  # noqa: PLR0913, PLR0917 - ATen convolution_backward schema
    grad_output: torch.Tensor,
    input_t: torch.Tensor,
    weight: torch.Tensor,
    bias_sizes: "Sequence[int] | None",
    stride: "Sequence[int]",
    padding: "Sequence[int]",
    dilation: "Sequence[int]",
    transposed: bool,
    output_padding: "Sequence[int]",
    groups: int,
    output_mask: "Sequence[bool]",
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    del bias_sizes
    if transposed:
        msg = "Chestnut convolution_backward does not support transposed output"
        raise RuntimeError(msg)
    if any(int(v) != 0 for v in output_padding):
        msg = "Chestnut convolution_backward supports only zero output_padding"
        raise RuntimeError(msg)
    if input_t.dim() != _RANK_4D or weight.dim() != _RANK_4D or grad_output.dim() != _RANK_4D:
        msg = "Chestnut convolution_backward supports only 4D NCHW tensors"
        raise RuntimeError(msg)
    if (
        input_t.dtype not in _CONV_DTYPES
        or weight.dtype != input_t.dtype
        or grad_output.dtype != input_t.dtype
    ):
        msg = (
            "Chestnut convolution_backward requires matching float32, bfloat16, or float16 tensors"
        )
        raise RuntimeError(msg)

    sh, sw = _pair(stride, "stride", allow_zero=False)
    ph, pw = _pair(padding, "padding", allow_zero=True)
    dh, dw = _pair(dilation, "dilation", allow_zero=False)
    n, c_in, in_h, in_w = input_t.shape
    c_out, c_in_g, kh, kw = weight.shape
    out_h, out_w = conv2d_output_size(in_h, in_w, kh, kw, sh, sw, ph, pw, dh, dw)
    if tuple(grad_output.shape) != (n, c_out, out_h, out_w):
        msg = "Chestnut convolution_backward grad_output shape does not match the convolution"
        raise RuntimeError(msg)

    need_in, need_w, need_b = bool(output_mask[0]), bool(output_mask[1]), bool(output_mask[2])
    grad_bias = reduce(_OP.SUM, grad_output, [0, 2, 3]) if need_b else None
    if n == 0:
        grad_in = fill_(torch.empty_like(input_t), 0) if need_in else None
        grad_w = fill_(torch.empty_like(weight), 0) if need_w else None
        return grad_in, grad_w, grad_bias

    go = _positive_strides(grad_output)
    dt = dtype_to_runtime(input_t)
    ctx = context_for(input_t)
    c_out_g = c_out // groups
    k_col = c_in_g * kh * kw
    l_spatial = n * out_h * out_w

    grad_gcnl: torch.Tensor | None = None
    if need_in or need_w:
        grad_gcnl = torch.empty(
            (groups, c_out_g, l_spatial), dtype=input_t.dtype, device=input_t.device
        )
        ctx.run_amd_im2col(
            AmdConvLayoutSpec(
                operation=AmdIm2ColOperation.NCHW_TO_GCNL,
                dtype=dt,
                in_va=go.data_ptr(),
                out_va=grad_gcnl.data_ptr(),
                batch=n,
                channels=c_out,
                out_h=out_h,
                out_w=out_w,
                groups=groups,
                in_strides=(go.stride(0), go.stride(1), go.stride(2), go.stride(3)),
            )
        )

    grad_in = None
    if need_in and grad_gcnl is not None:
        w_mat = weight.contiguous().reshape(groups, c_out_g, k_col)
        grad_col = _batched_conv_gemm(w_mat.transpose(1, 2), grad_gcnl)
        grad_in = torch.empty(input_t.shape, dtype=input_t.dtype, device=input_t.device)
        ctx.run_amd_im2col(
            AmdIm2ColSpec(
                operation=AmdIm2ColOperation.COL2IM,
                dtype=dt,
                in_va=grad_col.data_ptr(),
                out_va=grad_in.data_ptr(),
                batch=n,
                channels=c_in,
                in_h=in_h,
                in_w=in_w,
                kernel_h=kh,
                kernel_w=kw,
                groups=groups,
                stride_h=sh,
                stride_w=sw,
                pad_h=ph,
                pad_w=pw,
                dilation_h=dh,
                dilation_w=dw,
            )
        )

    grad_w = None
    if need_w and grad_gcnl is not None:
        x = _positive_strides(input_t)
        col = torch.empty((groups, k_col, l_spatial), dtype=x.dtype, device=x.device)
        ctx.run_amd_im2col(
            AmdIm2ColSpec(
                operation=AmdIm2ColOperation.IM2COL,
                dtype=dt,
                in_va=x.data_ptr(),
                out_va=col.data_ptr(),
                batch=n,
                channels=c_in,
                in_h=in_h,
                in_w=in_w,
                kernel_h=kh,
                kernel_w=kw,
                groups=groups,
                stride_h=sh,
                stride_w=sw,
                pad_h=ph,
                pad_w=pw,
                dilation_h=dh,
                dilation_w=dw,
                in_strides=(x.stride(0), x.stride(1), x.stride(2), x.stride(3)),
            )
        )
        grad_w = _batched_conv_gemm(grad_gcnl, col.transpose(1, 2)).reshape(weight.shape)

    return grad_in, grad_w, grad_bias


def _check_pool_tensor(tensor: torch.Tensor, name: str) -> tuple[torch.Tensor, bool]:
    if tensor.dim() not in {3, 4}:
        msg = f"Chestnut {name} expects a 3D or 4D tensor, got {tensor.dim()}D"
        raise RuntimeError(msg)
    if tensor.dtype not in _CONV_DTYPES:
        msg = f"Chestnut {name} is not implemented for {tensor.dtype}"
        raise RuntimeError(msg)
    squeezed = tensor.dim() == _RANK_3D
    t4 = _positive_strides(tensor.unsqueeze(0) if squeezed else tensor)
    return t4, squeezed


def avg_pool2d(  # noqa: PLR0913, PLR0917 - ATen avg_pool2d schema
    self: torch.Tensor,
    kernel_size: "Sequence[int]",
    stride: "Sequence[int]" = (),
    padding: "Sequence[int]" = (0, 0),
    ceil_mode: bool = False,
    count_include_pad: bool = True,
    divisor_override: int | None = None,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    x4, squeezed = _check_pool_tensor(self, "avg_pool2d")
    kh, kw = _pair(kernel_size, "kernel_size", allow_zero=False)
    sh, sw = (kh, kw) if not stride else _pair(stride, "stride", allow_zero=False)
    ph, pw = _pair(padding, "padding", allow_zero=True)
    if divisor_override is not None and divisor_override == 0:
        msg = "divisor must be not zero"
        raise RuntimeError(msg)
    n, c, in_h, in_w = x4.shape
    try:
        out_h, out_w = avg_pool2d_output_size(in_h, in_w, kh, kw, sh, sw, ph, pw, ceil_mode)
    except ValueError as exc:
        msg = f"Chestnut avg_pool2d: {exc}"
        raise RuntimeError(msg) from None

    res4 = torch.empty((n, c, out_h, out_w), dtype=self.dtype, device=self.device)
    if res4.numel() > 0:
        context_for(res4).run_amd_im2col(
            AmdPool2dSpec(
                operation=AmdIm2ColOperation.AVG_POOL2D_FORWARD,
                dtype=dtype_to_runtime(self),
                in_va=x4.data_ptr(),
                out_va=res4.data_ptr(),
                batch=n,
                channels=c,
                in_h=in_h,
                in_w=in_w,
                out_h=out_h,
                out_w=out_w,
                kernel_h=kh,
                kernel_w=kw,
                stride_h=sh,
                stride_w=sw,
                pad_h=ph,
                pad_w=pw,
                count_include_pad=count_include_pad,
                divisor_override=0 if divisor_override is None else int(divisor_override),
                in_strides=(x4.stride(0), x4.stride(1), x4.stride(2), x4.stride(3)),
            )
        )
    result = res4.squeeze(0) if squeezed else res4
    return result if out is None else copy_into(out, result)


def avg_pool2d_backward(  # noqa: PLR0913, PLR0917 - ATen avg_pool2d_backward schema
    grad_output: torch.Tensor,
    self: torch.Tensor,
    kernel_size: "Sequence[int]",
    stride: "Sequence[int]",
    padding: "Sequence[int]",
    ceil_mode: bool,
    count_include_pad: bool,
    divisor_override: int | None,
    *,
    grad_input: torch.Tensor | None = None,
) -> torch.Tensor:
    x4, squeezed = _check_pool_tensor(self, "avg_pool2d_backward")
    go4, _ = _check_pool_tensor(grad_output, "avg_pool2d_backward")
    if grad_output.dtype != self.dtype:
        msg = "avg_pool2d_backward grad_output dtype must match input dtype"
        raise RuntimeError(msg)
    kh, kw = _pair(kernel_size, "kernel_size", allow_zero=False)
    sh, sw = (kh, kw) if not stride else _pair(stride, "stride", allow_zero=False)
    ph, pw = _pair(padding, "padding", allow_zero=True)
    if divisor_override is not None and divisor_override == 0:
        msg = "divisor must be not zero"
        raise RuntimeError(msg)
    n, c, in_h, in_w = x4.shape
    out_h, out_w = avg_pool2d_output_size(in_h, in_w, kh, kw, sh, sw, ph, pw, ceil_mode)
    if tuple(go4.shape) != (n, c, out_h, out_w):
        msg = f"avg_pool2d_backward grad_output shape {list(go4.shape)} != {[n, c, out_h, out_w]}"
        raise RuntimeError(msg)

    gi4 = torch.empty((n, c, in_h, in_w), dtype=self.dtype, device=self.device)
    if gi4.numel() > 0:
        context_for(gi4).run_amd_im2col(
            AmdPool2dSpec(
                operation=AmdIm2ColOperation.AVG_POOL2D_BACKWARD,
                dtype=dtype_to_runtime(self),
                in_va=go4.data_ptr(),
                out_va=gi4.data_ptr(),
                batch=n,
                channels=c,
                in_h=in_h,
                in_w=in_w,
                out_h=out_h,
                out_w=out_w,
                kernel_h=kh,
                kernel_w=kw,
                stride_h=sh,
                stride_w=sw,
                pad_h=ph,
                pad_w=pw,
                count_include_pad=count_include_pad,
                divisor_override=0 if divisor_override is None else int(divisor_override),
                in_strides=(go4.stride(0), go4.stride(1), go4.stride(2), go4.stride(3)),
            )
        )
    result = gi4.squeeze(0) if squeezed else gi4
    return result if grad_input is None else copy_into(grad_input, result)


def adaptive_avg_pool2d(self: torch.Tensor, output_size: "Sequence[int]") -> torch.Tensor:
    x4, squeezed = _check_pool_tensor(self, "adaptive_avg_pool2d")
    out_h, out_w = _pair(output_size, "output_size", allow_zero=True)
    n, c, in_h, in_w = x4.shape
    res4 = torch.empty((n, c, out_h, out_w), dtype=self.dtype, device=self.device)
    if res4.numel() > 0:
        if in_h == 0 or in_w == 0:
            msg = "adaptive_avg_pool2d: expected non-empty spatial dimensions"
            raise RuntimeError(msg)
        context_for(res4).run_amd_im2col(
            AmdPool2dSpec(
                operation=AmdIm2ColOperation.ADAPTIVE_AVG_POOL2D_FORWARD,
                dtype=dtype_to_runtime(self),
                in_va=x4.data_ptr(),
                out_va=res4.data_ptr(),
                batch=n,
                channels=c,
                in_h=in_h,
                in_w=in_w,
                out_h=out_h,
                out_w=out_w,
                in_strides=(x4.stride(0), x4.stride(1), x4.stride(2), x4.stride(3)),
            )
        )
    return res4.squeeze(0) if squeezed else res4


def adaptive_avg_pool2d_backward(
    grad_output: torch.Tensor, self: torch.Tensor, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    x4, squeezed = _check_pool_tensor(self, "_adaptive_avg_pool2d_backward")
    go4, _ = _check_pool_tensor(grad_output, "_adaptive_avg_pool2d_backward")
    if grad_output.dtype != self.dtype:
        msg = "_adaptive_avg_pool2d_backward grad_output dtype must match input dtype"
        raise RuntimeError(msg)
    n, c, in_h, in_w = x4.shape
    out_h, out_w = go4.size(2), go4.size(3)
    gi4 = torch.empty((n, c, in_h, in_w), dtype=self.dtype, device=self.device)
    if gi4.numel() > 0:
        if out_h == 0 or out_w == 0:
            res_zero = fill_(gi4.squeeze(0) if squeezed else gi4, 0)
            return res_zero if out is None else copy_into(out, res_zero)
        context_for(gi4).run_amd_im2col(
            AmdPool2dSpec(
                operation=AmdIm2ColOperation.ADAPTIVE_AVG_POOL2D_BACKWARD,
                dtype=dtype_to_runtime(self),
                in_va=go4.data_ptr(),
                out_va=gi4.data_ptr(),
                batch=n,
                channels=c,
                in_h=in_h,
                in_w=in_w,
                out_h=out_h,
                out_w=out_w,
                in_strides=(go4.stride(0), go4.stride(1), go4.stride(2), go4.stride(3)),
            )
        )
    res = gi4.squeeze(0) if squeezed else gi4
    return res if out is None else copy_into(out, res)


def _check_pool3d_tensor(self: torch.Tensor, name: str) -> tuple[torch.Tensor, bool]:
    if self.dim() not in {4, 5}:
        msg = f"Chestnut {name} expects a 4D or 5D tensor, got {self.dim()}D"
        raise RuntimeError(msg)
    if self.dtype not in _CONV_DTYPES:
        msg = f"Chestnut {name} is not implemented for {self.dtype}"
        raise RuntimeError(msg)
    squeezed = self.dim() == _RANK_4D
    return (self.unsqueeze(0) if squeezed else self), squeezed


def adaptive_avg_pool3d(
    self: torch.Tensor, output_size: "Sequence[int]", *, out: torch.Tensor | None = None
) -> torch.Tensor:
    x5, squeezed = _check_pool3d_tensor(self, "adaptive_avg_pool3d")
    out_d, out_h, out_w = _triple(output_size, "output_size", allow_zero=True)
    n, c, d, h, w = x5.shape
    if 0 in (n, c, out_d, out_h, out_w):
        res5 = torch.empty((n, c, out_d, out_h, out_w), dtype=self.dtype, device=self.device)
        res = res5.squeeze(0) if squeezed else res5
        return res if out is None else copy_into(out, res)
    work = x5.to(torch.float32) if self.dtype in REDUCED_FLOATS else x5
    stage_hw = adaptive_avg_pool2d(work.reshape(n, c * d, h, w), (out_h, out_w))
    stage_dhw = adaptive_avg_pool2d(
        stage_hw.reshape(n, c, d, out_h * out_w), (out_d, out_h * out_w)
    ).reshape(n, c, out_d, out_h, out_w)
    res5 = stage_dhw.to(self.dtype) if stage_dhw.dtype != self.dtype else stage_dhw
    res = res5.squeeze(0) if squeezed else res5
    return res if out is None else copy_into(out, res)


def adaptive_avg_pool3d_backward(
    grad_output: torch.Tensor, self: torch.Tensor, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    x5, squeezed = _check_pool3d_tensor(self, "_adaptive_avg_pool3d_backward")
    go5, _ = _check_pool3d_tensor(grad_output, "_adaptive_avg_pool3d_backward")
    if grad_output.dtype != self.dtype:
        msg = "_adaptive_avg_pool3d_backward grad_output dtype must match input dtype"
        raise RuntimeError(msg)
    n, c, d, h, w = x5.shape
    out_d, out_h, out_w = go5.size(2), go5.size(3), go5.size(4)
    if 0 in (n, c, d, h, w):
        res5 = torch.empty((n, c, d, h, w), dtype=self.dtype, device=self.device)
        res = res5.squeeze(0) if squeezed else res5
        return res if out is None else copy_into(out, res)
    if 0 in (out_d, out_h, out_w):
        res5 = fill_(torch.empty((n, c, d, h, w), dtype=self.dtype, device=self.device), 0)
        res = res5.squeeze(0) if squeezed else res5
        return res if out is None else copy_into(out, res)
    go_fp = go5.to(torch.float32) if self.dtype in REDUCED_FLOATS else go5
    d_carrier = torch.empty((n, c, d, out_h * out_w), dtype=torch.float32, device=self.device)
    grad_stage_hw = adaptive_avg_pool2d_backward(
        go_fp.reshape(n, c, out_d, out_h * out_w), d_carrier
    )
    hw_carrier = torch.empty((n, c * d, h, w), dtype=torch.float32, device=self.device)
    grad_work = adaptive_avg_pool2d_backward(
        grad_stage_hw.reshape(n, c * d, out_h, out_w), hw_carrier
    ).reshape(n, c, d, h, w)
    res5 = grad_work.to(self.dtype) if grad_work.dtype != self.dtype else grad_work
    res = res5.squeeze(0) if squeezed else res5
    return res if out is None else copy_into(out, res)


def avg_pool3d(  # noqa: PLR0913, PLR0917 - ATen avg_pool3d schema
    self: torch.Tensor,
    kernel_size: "Sequence[int]",
    stride: "Sequence[int]" = (),
    padding: "Sequence[int]" = (0, 0, 0),
    ceil_mode: bool = False,
    count_include_pad: bool = True,
    divisor_override: int | None = None,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    x5, squeezed = _check_pool3d_tensor(self, "avg_pool3d")
    kd, kh, kw = _triple(kernel_size, "kernel_size", allow_zero=False)
    sd, sh, sw = (kd, kh, kw) if not stride else _triple(stride, "stride", allow_zero=False)
    pd, ph, pw = _triple(padding, "padding", allow_zero=True)
    n, c, d, h, w = x5.shape
    work = x5.to(torch.float32) if self.dtype in REDUCED_FLOATS else x5
    hw_div = 1 if divisor_override is not None else None
    stage_hw = avg_pool2d(
        work.reshape(n, c * d, h, w),
        (kh, kw),
        (sh, sw),
        (ph, pw),
        ceil_mode=ceil_mode,
        count_include_pad=count_include_pad,
        divisor_override=hw_div,
    )
    out_h, out_w = stage_hw.size(2), stage_hw.size(3)
    stage_dhw = avg_pool2d(
        stage_hw.reshape(n, c, d, out_h * out_w),
        (kd, 1),
        (sd, 1),
        (pd, 0),
        ceil_mode=ceil_mode,
        count_include_pad=count_include_pad,
        divisor_override=divisor_override,
    ).reshape(n, c, -1, out_h, out_w)
    res5 = stage_dhw.to(self.dtype) if stage_dhw.dtype != self.dtype else stage_dhw
    res = res5.squeeze(0) if squeezed else res5
    return res if out is None else copy_into(out, res)


def avg_pool3d_backward(  # noqa: PLR0913, PLR0917 - ATen avg_pool3d_backward schema
    grad_output: torch.Tensor,
    self: torch.Tensor,
    kernel_size: "Sequence[int]",
    stride: "Sequence[int]",
    padding: "Sequence[int]",
    ceil_mode: bool,
    count_include_pad: bool,
    divisor_override: int | None,
    *,
    grad_input: torch.Tensor | None = None,
) -> torch.Tensor:
    x5, squeezed = _check_pool3d_tensor(self, "avg_pool3d_backward")
    go5, _ = _check_pool3d_tensor(grad_output, "avg_pool3d_backward")
    if grad_output.dtype != self.dtype:
        msg = "avg_pool3d_backward grad_output dtype must match input dtype"
        raise RuntimeError(msg)
    kd, kh, kw = _triple(kernel_size, "kernel_size", allow_zero=False)
    sd, sh, sw = (kd, kh, kw) if not stride else _triple(stride, "stride", allow_zero=False)
    pd, ph, pw = _triple(padding, "padding", allow_zero=True)
    n, c, d, h, w = x5.shape
    out_d, out_h, out_w = go5.size(2), go5.size(3), go5.size(4)
    if 0 in (n, c, d, h, w):
        res5 = torch.empty((n, c, d, h, w), dtype=self.dtype, device=self.device)
        res = res5.squeeze(0) if squeezed else res5
        return res if grad_input is None else copy_into(grad_input, res)
    go_fp = go5.to(torch.float32) if self.dtype in REDUCED_FLOATS else go5
    d_carrier = torch.empty((n, c, d, out_h * out_w), dtype=torch.float32, device=self.device)
    grad_stage_hw = avg_pool2d_backward(
        go_fp.reshape(n, c, out_d, out_h * out_w),
        d_carrier,
        (kd, 1),
        (sd, 1),
        (pd, 0),
        ceil_mode,
        count_include_pad,
        divisor_override,
    )
    hw_div = 1 if divisor_override is not None else None
    hw_carrier = torch.empty((n, c * d, h, w), dtype=torch.float32, device=self.device)
    grad_work = avg_pool2d_backward(
        grad_stage_hw.reshape(n, c * d, out_h, out_w),
        hw_carrier,
        (kh, kw),
        (sh, sw),
        (ph, pw),
        ceil_mode,
        count_include_pad,
        hw_div,
    ).reshape(n, c, d, h, w)
    res5 = grad_work.to(self.dtype) if grad_work.dtype != self.dtype else grad_work
    res = res5.squeeze(0) if squeezed else res5
    return res if grad_input is None else copy_into(grad_input, res)


def cdist_forward(
    x1: torch.Tensor,
    x2: torch.Tensor,
    p: float,
    compute_mode: int | None = None,
) -> torch.Tensor:
    del compute_mode
    if x1.dim() < _RANK_2D or x2.dim() < _RANK_2D:
        msg = "cdist expects at least 2D tensors"
        raise RuntimeError(msg)
    if x1.dtype != x2.dtype or x1.dtype not in _CONV_DTYPES:
        msg = f"chestnut cdist requires matching floating tensors, got {x1.dtype} and {x2.dtype}"
        raise NotImplementedError(msg)
    if x1.size(-1) != x2.size(-1):
        msg = f"cdist feature dimension mismatch: {x1.size(-1)} vs {x2.size(-1)}"
        raise RuntimeError(msg)
    if p < 0:
        msg = f"cdist only supports non-negative p values, got {p}"
        raise RuntimeError(msg)

    batch_shape = torch.broadcast_shapes(x1.shape[:-2], x2.shape[:-2])
    out_shape = (*batch_shape, x1.size(-2), x2.size(-2))
    if math.prod(out_shape) == 0 or x1.size(-1) == 0:
        return fill_(torch.empty(out_shape, dtype=x1.dtype, device=x1.device), 0)

    a = x1.to(torch.float32) if x1.dtype in REDUCED_FLOATS else x1
    b = x2.to(torch.float32) if x2.dtype in REDUCED_FLOATS else x2
    diff = unary(_OP.ABS, binary(_OP.SUB, a.unsqueeze(-2), b.unsqueeze(-3)))
    if p == 0.0:
        res = reduce(_OP.SUM, binary(_OP.NE, diff, 0), [-1], dtype=torch.float32)
    elif math.isinf(p):
        res = reduce(_OP.AMAX, diff, [-1])
    elif p == 1.0:
        res = reduce(_OP.SUM, diff, [-1])
    elif p == _L2_NORM:
        res = unary(_OP.SQRT, reduce(_OP.SUM, binary(_OP.MUL, diff, diff), [-1]))
    else:
        res = unary(
            _OP.POW_SCALAR,
            reduce(_OP.SUM, unary(_OP.POW_SCALAR, diff, scalar=float(p)), [-1]),
            scalar=1.0 / float(p),
        )
    return res.to(x1.dtype) if res.dtype != x1.dtype else res


def pdist_forward(self: torch.Tensor, p: float = 2.0) -> torch.Tensor:
    if self.dim() != _RANK_2D:
        msg = f"pdist only supports 2D tensors, got: {self.dim()}D"
        raise RuntimeError(msg)
    if self.dtype not in _CONV_DTYPES:
        msg = f"chestnut pdist does not support dtype {self.dtype}"
        raise NotImplementedError(msg)
    n = self.size(0)
    pairs = n * (n - 1) // 2
    if pairs == 0:
        return torch.empty((0,), dtype=self.dtype, device=self.device)
    full = cdist_forward(self, self, p, None)
    idx = arange(0, n, dtype=torch.int64, device=self.device)
    upper_mask = binary(_OP.LT, idx.unsqueeze(1), idx.unsqueeze(0))
    return masked_select(full, upper_mask)


def _avg_pool2d_out(  # noqa: PLR0913, PLR0917 - ATen avg_pool2d.out schema
    self: torch.Tensor,
    kernel_size: "Sequence[int]",
    stride: "Sequence[int]" = (),
    padding: "Sequence[int]" = (0, 0),
    ceil_mode: bool = False,
    count_include_pad: bool = True,
    divisor_override: int | None = None,
    *,
    out: torch.Tensor,
) -> torch.Tensor:
    return avg_pool2d(
        self, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override, out=out
    )


def _avg_pool2d_backward_out(  # noqa: PLR0913, PLR0917 - ATen avg_pool2d_backward.grad_input schema
    grad_output: torch.Tensor,
    self: torch.Tensor,
    kernel_size: "Sequence[int]",
    stride: "Sequence[int]",
    padding: "Sequence[int]",
    ceil_mode: bool,
    count_include_pad: bool,
    divisor_override: int | None,
    *,
    grad_input: torch.Tensor,
) -> torch.Tensor:
    return avg_pool2d_backward(
        grad_output,
        self,
        kernel_size,
        stride,
        padding,
        ceil_mode,
        count_include_pad,
        divisor_override,
        grad_input=grad_input,
    )


def _avg_pool3d_out(  # noqa: PLR0913, PLR0917 - ATen avg_pool3d.out schema
    self: torch.Tensor,
    kernel_size: "Sequence[int]",
    stride: "Sequence[int]" = (),
    padding: "Sequence[int]" = (0, 0, 0),
    ceil_mode: bool = False,
    count_include_pad: bool = True,
    divisor_override: int | None = None,
    *,
    out: torch.Tensor,
) -> torch.Tensor:
    return avg_pool3d(
        self, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override, out=out
    )


def _avg_pool3d_backward_out(  # noqa: PLR0913, PLR0917 - ATen avg_pool3d_backward.grad_input schema
    grad_output: torch.Tensor,
    self: torch.Tensor,
    kernel_size: "Sequence[int]",
    stride: "Sequence[int]",
    padding: "Sequence[int]",
    ceil_mode: bool,
    count_include_pad: bool,
    divisor_override: int | None,
    *,
    grad_input: torch.Tensor,
) -> torch.Tensor:
    return avg_pool3d_backward(
        grad_output,
        self,
        kernel_size,
        stride,
        padding,
        ceil_mode,
        count_include_pad,
        divisor_override,
        grad_input=grad_input,
    )


def _impls() -> "dict[str, Callable[..., object]]":
    return {
        "index.Tensor": index,
        "index_put": lambda self, indices, values, accumulate=False: index_put(
            self, indices, values, accumulate
        ),
        "index_put_": lambda self, indices, values, accumulate=False: index_put(
            self, indices, values, accumulate, out=self
        ),
        "topk": topk,
        "topk.values": _topk_out,
        "multinomial": multinomial,
        "flip": flip,
        "cumsum": cumsum,
        "cumsum_": lambda self, dim, *, dtype=None: cumsum(self, dim, dtype=dtype, out=self),
        "cumsum.out": lambda self, dim, *, dtype=None, out: cumsum(self, dim, dtype=dtype, out=out),
        "cumprod": cumprod,
        "cumprod_": lambda self, dim, *, dtype=None: cumprod(self, dim, dtype=dtype, out=self),
        "cumprod.out": lambda self, dim, *, dtype=None, out: cumprod(
            self, dim, dtype=dtype, out=out
        ),
        "nonzero": nonzero,
        "nonzero.out": lambda self, *, out: nonzero(self, out=out),
        "masked_select": masked_select,
        "masked_select.out": lambda self, mask, *, out: masked_select(self, mask, out=out),
        "masked_scatter": masked_scatter,
        "masked_scatter_": masked_scatter_,
        "sort": lambda self, dim=-1, descending=False: sort(self, dim, descending),
        "sort.values": lambda self, dim=-1, descending=False, *, values, indices: sort(
            self, dim, descending, values=values, indices=indices
        ),
        "sort.stable": lambda self, *, stable=None, dim=-1, descending=False: sort(
            self, dim, descending, stable=stable
        ),
        "sort.values_stable": (
            lambda self, *, stable=None, dim=-1, descending=False, values, indices: sort(
                self, dim, descending, stable=stable, values=values, indices=indices
            )
        ),
        "copy": copy_functional,
        "scatter.src": scatter_src,
        "scatter_.src": lambda self, dim, index, src: scatter_src(self, dim, index, src, out=self),
        "scatter.src_out": lambda self, dim, index, src, *, out: scatter_src(
            self, dim, index, src, out=out
        ),
        "scatter.reduce": lambda self, dim, index, src, *, reduce: scatter_legacy_reduce(
            self, dim, index, src, reduce_mode=reduce
        ),
        "scatter_.reduce": lambda self, dim, index, src, *, reduce: scatter_legacy_reduce(
            self, dim, index, src, reduce_mode=reduce, out=self
        ),
        "scatter.value_reduce": lambda self, dim, index, value, *, reduce: scatter_legacy_reduce(
            self, dim, index, value, reduce_mode=reduce
        ),
        "scatter_.value_reduce": lambda self, dim, index, value, *, reduce: scatter_legacy_reduce(
            self, dim, index, value, reduce_mode=reduce, out=self
        ),
        "scatter_add": scatter_add,
        "scatter_add_": lambda self, dim, index, src: scatter_add(self, dim, index, src, out=self),
        "scatter_add.out": lambda self, dim, index, src, *, out: scatter_add(
            self, dim, index, src, out=out
        ),
        "scatter_reduce.two": (
            lambda self, dim, index, src, reduce, *, include_self=True: scatter_reduce_two(
                self, dim, index, src, reduce, include_self=include_self
            )
        ),
        "scatter_reduce_.two": (
            lambda self, dim, index, src, reduce, *, include_self=True: scatter_reduce_two(
                self, dim, index, src, reduce, include_self=include_self, out=self
            )
        ),
        "scatter_reduce.two_out": (
            lambda self, dim, index, src, reduce, *, include_self=True, out: scatter_reduce_two(
                self, dim, index, src, reduce, include_self=include_self, out=out
            )
        ),
        "avg_pool2d": avg_pool2d,
        "avg_pool2d.out": _avg_pool2d_out,
        "avg_pool2d_backward": avg_pool2d_backward,
        "avg_pool2d_backward.grad_input": _avg_pool2d_backward_out,
        "_adaptive_avg_pool2d_backward": adaptive_avg_pool2d_backward,
        "_adaptive_avg_pool2d_backward.out": (
            lambda grad_output, self, *, out: adaptive_avg_pool2d_backward(
                grad_output, self, out=out
            )
        ),
        "_adaptive_avg_pool3d": adaptive_avg_pool3d,
        "_adaptive_avg_pool3d.out": lambda self, output_size, *, out: adaptive_avg_pool3d(
            self, output_size, out=out
        ),
        "_adaptive_avg_pool3d_backward": adaptive_avg_pool3d_backward,
        "_adaptive_avg_pool3d_backward.out": (
            lambda grad_output, self, *, out: adaptive_avg_pool3d_backward(
                grad_output, self, out=out
            )
        ),
        "avg_pool3d": avg_pool3d,
        "avg_pool3d.out": _avg_pool3d_out,
        "avg_pool3d_backward": avg_pool3d_backward,
        "avg_pool3d_backward.grad_input": _avg_pool3d_backward_out,
        "_cdist_forward": cdist_forward,
        "_pdist_forward": pdist_forward,
    }


_library: torch.library.Library | None = None


def register() -> None:
    global _library  # noqa: PLW0603 - registration must outlive this call
    if _library is not None:
        return
    library = torch.library.Library("aten", "IMPL")
    for name, kernel in _impls().items():
        library.impl(name, labelled(name, kernel), "PrivateUse1")
    _library = library
