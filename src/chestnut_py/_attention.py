import math
import struct
from typing import TYPE_CHECKING

import torch

from chestnut_py import _generic, _reserve_rng_state
from chestnut_py._op_common import (
    broadcast_strides,
    fill_,
    labelled,
    operand,
    run_generic,
)
from chestnut_runtime import AmdGenericOperation

_OP = AmdGenericOperation

if TYPE_CHECKING:
    from collections.abc import Sequence

_FORWARD = "_scaled_dot_product_fused_attention_overrideable"
_BACKWARD = "_scaled_dot_product_fused_attention_overrideable_backward"
_RANK = 4
_BIAS_GRAD = 3
_REDUCED = (torch.bfloat16, torch.float16)


def _check(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, dropout_p: float) -> None:
    dtype = query.dtype
    if dtype not in _REDUCED or key.dtype != dtype or value.dtype != dtype:
        msg = (
            "chestnut overrideable attention needs bfloat16 or float16 query, key and value "
            f"of one dtype, got {query.dtype}, {key.dtype} and {value.dtype}"
        )
        raise NotImplementedError(msg)
    if query.dim() != _RANK or key.dim() != _RANK or value.dim() != _RANK:
        msg = "chestnut overrideable attention needs 4-D (batch, heads, length, size) inputs"
        raise NotImplementedError(msg)
    if not 0.0 <= dropout_p <= 1.0:
        msg = f"dropout probability has to be between 0 and 1, but got {dropout_p}"
        raise RuntimeError(msg)


def _pack_u64_cpu(value: int) -> torch.Tensor:
    signed = struct.unpack("<q", struct.pack("<Q", value & 0xFFFFFFFFFFFFFFFF))[0]
    return torch.tensor(signed, dtype=torch.int64, device="cpu")


def _unpack_u64(tensor: torch.Tensor) -> int:
    return int(struct.unpack("<Q", struct.pack("<q", int(tensor.item())))[0])


def _dropout_extras(seed: int, offset: int) -> tuple[int, int, int, int]:
    base = (seed + offset) & 0xFFFFFFFFFFFFFFFF
    return (base & 0xFFFFFFFF, (base >> 32) & 0xFFFFFFFF, 0, -1)


def _batched(tensor: torch.Tensor) -> torch.Tensor:
    batch, heads, rows, columns = tensor.shape
    return tensor.reshape(batch * heads, rows, columns)


def _scores(
    query: torch.Tensor,
    key: torch.Tensor,
    attn_bias: torch.Tensor | None,
    *,
    is_causal: bool,
    scale: float | None,
) -> torch.Tensor:
    batch, heads, length, size = query.shape
    keys = key.size(2)
    scores = _generic.wmma_matmul(
        _batched(query), _batched(key).transpose(1, 2), torch.float32
    ).view(batch, heads, length, keys)
    factor = 1.0 / math.sqrt(size) if scale is None else float(scale)
    if is_causal:
        # math's mask is ones(L, S).tril(): key j is hidden from query i when j > i.
        rows = torch.arange(length, device=query.device).view(length, 1)
        columns = torch.arange(keys, device=query.device)
        attn_bias = torch.where(columns > rows, -math.inf, 0.0)
    if attn_bias is None:
        return _generic.binary(_OP.MUL, scores, factor, out=scores)
    return _generic.binary(_OP.ADD, attn_bias, scores, alpha=factor, out=scores)


def _check_mask(attn_bias: torch.Tensor | None, *, is_causal: bool) -> None:
    if attn_bias is not None and is_causal:
        msg = (
            "_scaled_dot_product_attention: Explicit attn_mask should not be set when "
            "is_causal=True"
        )
        raise RuntimeError(msg)


def _empty(like: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return torch.empty(0, dtype=dtype, device=like.device)


def attention_forward(  # noqa: PLR0913, PLR0917 - ATen schema
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    return_debug_mask: bool = False,
    *,
    scale: float | None = None,
) -> tuple[object, ...]:
    _check(query, key, value, dropout_p)
    _check_mask(attn_bias, is_causal=is_causal)
    if return_debug_mask:
        msg = "chestnut overrideable attention does not return a debug mask"
        raise NotImplementedError(msg)
    batch, heads, length, _size = query.shape
    keys = key.size(2)
    long = torch.int64
    if dropout_p == 1.0:
        output = fill_(
            torch.empty(
                (batch, heads, length, value.size(-1)), dtype=query.dtype, device=query.device
            ),
            0.0,
        )
        logsumexp = fill_(
            torch.empty((batch, heads, length), dtype=torch.float32, device=query.device),
            math.inf,
        )
        return (
            output,
            logsumexp,
            _empty(query, long),
            _empty(query, long),
            0,
            0,
            _pack_u64_cpu(0),
            _pack_u64_cpu(0),
            _empty(query, query.dtype),
        )
    scores = _scores(query, key, attn_bias, is_causal=is_causal, scale=scale)
    # A fully masked row has peak -inf; shifting it by 0 instead keeps exp() at 0, not NaN.
    peak = scores.amax(-1, keepdim=True)
    peak = torch.where(peak == -math.inf, 0.0, peak)
    _generic.binary(_OP.SUB, scores, peak, out=scores)
    exps = _generic.unary(_OP.EXP, scores, out=scores)
    total = exps.sum(-1, keepdim=True)
    empty_row = total == 0
    # logsumexp is +inf for a fully masked row, so the backward recomputes P = 0 there.
    logsumexp = torch.where(empty_row, math.inf, peak + total.log()).squeeze(-1)
    inverse = torch.where(empty_row, 0.0, total.reciprocal())
    probs = torch.empty(scores.shape, dtype=query.dtype, device=query.device)
    if dropout_p > 0.0:
        seed, offset = _reserve_rng_state(probs.numel())
        scale_drop = 1.0 / (1.0 - dropout_p)
        run_generic(
            _OP.DROPOUT,
            probs,
            (
                operand(exps, broadcast_strides(exps, probs.shape)),
                operand(inverse, broadcast_strides(inverse, probs.shape)),
            ),
            (dropout_p, scale_drop),
            _dropout_extras(seed, offset),
        )
        seed_tensor, offset_tensor = _pack_u64_cpu(seed), _pack_u64_cpu(offset)
    else:
        _generic.binary(_OP.MUL, exps, inverse, out=probs)
        seed_tensor, offset_tensor = _empty(query, long), _empty(query, long)
    output = _generic.wmma_matmul(probs.view(batch * heads, length, keys), _batched(value)).view(
        batch, heads, length, value.size(-1)
    )
    return (
        output,
        logsumexp,
        _empty(query, long),
        _empty(query, long),
        0,
        0,
        seed_tensor,
        offset_tensor,
        _empty(query, query.dtype),
    )


def attention_backward(  # noqa: PLR0913, PLR0917 - ATen schema
    grad_out: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: torch.Tensor | None,
    grad_input_mask: "Sequence[bool]",
    out: torch.Tensor,
    logsumexp: torch.Tensor,
    cum_seq_q: torch.Tensor,
    cum_seq_k: torch.Tensor,
    max_q: int,
    max_k: int,
    dropout_p: float,
    is_causal: bool,
    philox_seed: torch.Tensor,
    philox_offset: torch.Tensor,
    *,
    scale: float | None = None,
) -> tuple[torch.Tensor | None, ...]:
    del cum_seq_q, cum_seq_k, max_q, max_k
    _check(query, key, value, dropout_p)
    _check_mask(attn_bias, is_causal=is_causal)
    if grad_input_mask[_BIAS_GRAD]:
        msg = "chestnut overrideable attention does not compute a gradient for attn_bias"
        raise NotImplementedError(msg)
    if grad_out.dtype != query.dtype or out.dtype != query.dtype:
        msg = f"chestnut attention backward needs grad_out and out in {query.dtype}"
        raise NotImplementedError(msg)
    if dropout_p == 1.0:
        return (
            fill_(torch.empty_like(query), 0.0),
            fill_(torch.empty_like(key), 0.0),
            fill_(torch.empty_like(value), 0.0),
            None,
        )
    batch, heads, length, size = query.shape
    keys = key.size(2)
    factor = 1.0 / math.sqrt(size) if scale is None else float(scale)
    scores = _scores(query, key, attn_bias, is_causal=is_causal, scale=scale)
    _generic.binary(_OP.SUB, scores, logsumexp.unsqueeze(-1), out=scores)
    probs = _generic.unary(_OP.EXP, scores, out=scores)
    grad_out3 = _batched(grad_out)
    if dropout_p > 0.0:
        drop_extras = _dropout_extras(_unpack_u64(philox_seed), _unpack_u64(philox_offset))
        scale_drop = 1.0 / (1.0 - dropout_p)
        probs_drop = torch.empty(probs.shape, dtype=query.dtype, device=query.device)
        run_generic(
            _OP.DROPOUT,
            probs_drop,
            (operand(probs, probs.stride()), None),
            (dropout_p, scale_drop),
            drop_extras,
        )
        probs_low = probs_drop.view(batch * heads, length, keys)
    else:
        drop_extras = (0, 0, 0, -1)
        scale_drop = 1.0
        probs_low = probs.to(query.dtype).view(batch * heads, length, keys)
    grad_value = _generic.wmma_matmul(probs_low.transpose(1, 2), grad_out3).view(value.shape)
    grad_probs = _generic.wmma_matmul(
        grad_out3, _batched(value).transpose(1, 2), torch.float32
    ).view(batch, heads, length, keys)
    if dropout_p > 0.0:
        # dP = dP_drop * mask * scale; delta = rowsum(dO * O) = rowsum(dP * P) still holds.
        run_generic(
            _OP.DROPOUT,
            grad_probs,
            (operand(grad_probs, grad_probs.stride()), None),
            (dropout_p, scale_drop),
            drop_extras,
        )
    delta = (grad_out.float() * out.float()).sum(-1, keepdim=True)
    shift = _generic.binary(_OP.MUL, delta, -factor)
    _generic.binary(_OP.ADD, shift, grad_probs, alpha=factor, out=grad_probs)
    grad_scores = torch.empty(probs.shape, dtype=query.dtype, device=query.device)
    _generic.binary(_OP.MUL, probs, grad_probs, out=grad_scores)
    grad_scores3 = grad_scores.view(batch * heads, length, keys)
    grad_query = _generic.wmma_matmul(grad_scores3, _batched(key)).view(query.shape)
    grad_key = _generic.wmma_matmul(grad_scores3.transpose(1, 2), _batched(query)).view(key.shape)
    return grad_query, grad_key, grad_value, None


_library: torch.library.Library | None = None


def register() -> None:
    global _library  # noqa: PLW0603 - registration must outlive this call
    if _library is not None:
        return
    library = torch.library.Library("aten", "IMPL")
    for name, kernel in ((_FORWARD, attention_forward), (_BACKWARD, attention_backward)):
        library.impl(name, labelled(name, kernel), "PrivateUse1")
    _library = library
