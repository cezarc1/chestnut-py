import functools
import threading

import torch

from chestnut_py import _compat


class _Active(threading.local):
    def __init__(self) -> None:
        self.ops: list[_compat.OpOverload] = []


_active = _Active()
_library: torch.library.Library | None = None
_kernels: torch.library.Library | None = None

# Composite kernels of these operators call native ops Chestnut supports only in narrower
# forms (native_layer_norm's calls 3-D native_batch_norm), so they decompose instead.
_PREFER_DECOMPOSITION = ("native_layer_norm",)


def _unsupported(op: _compat.OpOverload, reason: str) -> NotImplementedError:
    return NotImplementedError(f"chestnut has no kernel for {op}: {reason}")


def _chestnut_inputs(values: list[object]) -> bool:
    return any(
        isinstance(value, torch.Tensor) and value.device.type == "chestnut" for value in values
    )


def _decompose(op: _compat.OpOverload, *args: object, **kwargs: object) -> object:
    if op in _active.ops:
        chain = " -> ".join(str(active) for active in (*_active.ops, op))
        raise _unsupported(op, f"its decomposition re-enters itself ({chain})")
    decomposition = _compat.decomposition_for(op)
    if decomposition is None:
        raise _unsupported(op, "PyTorch provides no decomposition")
    _active.ops.append(op)
    try:
        result = decomposition(*args, **kwargs)
    finally:
        _active.ops.pop()
    inputs, _ = _compat.tree_flatten((args, kwargs))
    outputs, _ = _compat.tree_flatten(result)
    if _chestnut_inputs(inputs) and any(
        isinstance(value, torch.Tensor) and value.device.type == "cpu" and value.dim() > 0
        for value in outputs
    ):
        raise _unsupported(op, "its decomposition produced a CPU tensor")
    return result


def install() -> None:
    global _library
    if _library is not None:
        return
    global _kernels
    library = torch.library.Library("_", "IMPL")
    _compat.register_backend_fallback(library, _decompose)
    kernels = torch.library.Library("aten", "IMPL")
    for name in _PREFER_DECOMPOSITION:
        op = getattr(torch.ops.aten, name).default
        kernels.impl(name, functools.partial(_decompose, op), "PrivateUse1")
    _library, _kernels = library, kernels
