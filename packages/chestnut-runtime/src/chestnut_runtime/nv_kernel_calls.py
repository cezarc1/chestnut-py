"""What every ``run_amd_*`` method of ``NvMemoryContext`` stands on: lock, kernels, launch.

``NvKernelCalls`` is the base of ``NvMemoryContext`` and of its family mixins
(``nv_elementwise_calls``, ``nv_coverage_calls``). It holds what a family method needs and
nothing a family owns: the lock every public method takes (``locked``, ``MemoryContext``'s
``_synchronized``), the refusal of a closed context or a card that must be reset, each kernel
built and compiled once per AMD identity with the block its text is written for, the launch
queued on ``NvContext`` with the AMD thread count turned into a grid, a compiled kernel's
argument size for the AMD packers, and the refusal of a dtype nvcc cannot compile.
"""

import threading
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from functools import wraps
from typing import TYPE_CHECKING, Concatenate, Final, ParamSpec, TypeVar, cast

from chestnut_runtime.amd_generic import AmdGenericOperand
from chestnut_runtime.amd_vector import AmdElementwiseDType
from chestnut_runtime.nv_compute import NvLaunchError
from chestnut_runtime.nv_context import NvContext, NvContextError
from chestnut_runtime.nv_kernels import NvKernelSource, amd_kernel
from chestnut_runtime.nv_launch import amd_geometry
from chestnut_runtime.nv_unsupported import NvUnsupportedError, NvUnsupportedOperations

if TYPE_CHECKING:
    from chestnut_runtime.amd_compiler import AmdKernelImage
    from chestnut_runtime.nv_memory_pool import NvMemoryPool

# nvcc's device code generation stops on __fp16, _Float16 and __bf16.
NO_KERNEL: Final = frozenset({AmdElementwiseDType.FP16, AmdElementwiseDType.BF16})
Operand = tuple[int, AmdElementwiseDType, tuple[int, ...]]


@dataclass(frozen=True, slots=True)
class _Segment:
    """What the AMD packers read of a compiled AMD kernel: the size they pad the bytes to."""

    kernarg_segment_size: int


def segment(size: int) -> "AmdKernelImage":
    """Stand in for a compiled kernel of ``size`` bytes of arguments: nvcc's parameter block."""
    # The packers take an ``AmdKernelImage`` (AMD's compiled kernel, which nvcc does not make)
    # and read only this attribute of it; AMD files are not changed on this branch.
    return cast("AmdKernelImage", _Segment(size))  # ty: ignore[disjoint-cast]


def operand(given: Operand) -> AmdGenericOperand:
    return AmdGenericOperand(given[0], given[1], tuple(given[2]))


def refuse_dtypes(method: str, operation: str, *dtypes: AmdElementwiseDType) -> None:
    for dtype in dtypes:
        if dtype in NO_KERNEL:
            raise NvUnsupportedError(operation=f"{method} {operation} in {dtype.value}")


_C = TypeVar("_C", bound="NvKernelCalls")
_P = ParamSpec("_P")
_R = TypeVar("_R")


def locked(method: "Callable[Concatenate[_C, _P], _R]") -> "Callable[Concatenate[_C, _P], _R]":
    """Run ``method`` holding the context's lock (``MemoryContext``'s ``_synchronized``)."""

    @wraps(method)
    def holding(self: _C, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        with self._lock:
            return method(self, *args, **kwargs)

    return holding


class NvKernelCalls(NvUnsupportedOperations):
    """The state and helpers the kernel families share; ``NvMemoryContext.__init__`` sets it."""

    _lock: threading.RLock
    _card: NvContext
    _pool: "NvMemoryPool"
    # Each kernel by its AMD identity (the family and its signature), and its block.
    _kernels: dict[Hashable, tuple[NvKernelSource, int]]
    _closed: bool

    def _usable(self) -> None:
        """Refuse, sending nothing, a closed context or a card that must be reset."""
        if self._closed:
            msg = "the NVIDIA context is closed"
            raise NvContextError(msg)
        self._card.usable()

    def _access(self, spans: Iterable[tuple[int, int]]) -> None:
        """Refuse, sending nothing, a span not wholly inside one live allocation, in order."""
        for va, nbytes in spans:
            self._pool.access(va, nbytes)

    def _kernel(
        self, key: Hashable, entry: str, source: Callable[[], str]
    ) -> tuple[NvKernelSource, int]:
        """Return the kernel for ``key`` and the block its text is written for; build it once."""
        known = self._kernels.get(key)
        if known is None:
            kernel = amd_kernel(entry, source())
            bound = self._card.launch_bound(kernel)  # compiles it, or takes it from the cache
            if bound is None or bound[1:] != (1, 1):
                msg = f"{entry}: launch bound {bound}; AMD kernel text needs one in x alone"
                raise NvLaunchError(msg)
            known = self._kernels[key] = kernel, bound[0]
        return known

    def _launch(self, kernel: NvKernelSource, args: bytes, threads: int, local: int) -> None:
        grid, block = amd_geometry(threads, local)  # refuses no threads: never a zero grid
        self._card.enqueue(kernel, args, grid=grid, block=block)


__all__ = [
    "NO_KERNEL",
    "NvKernelCalls",
    "Operand",
    "locked",
    "operand",
    "refuse_dtypes",
    "segment",
]
