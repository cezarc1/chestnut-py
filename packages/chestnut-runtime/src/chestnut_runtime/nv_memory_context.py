"""The RTX 4090 as PyTorch's context: the methods ``chestnut_py`` calls, on one ``NvContext``.

``chestnut_py`` talks to a context through ``MemoryContext``'s methods (its ``_protocol``
and the names its C++ bridge requires). ``NvMemoryContext`` answers them for the RTX 4090 by
reusing the AMD modules' own pure functions, so both cards run one path (design 2026-12-20):

* ``run_amd_generic``, ``run_amd_reduce``, ``run_amd_fp32_matmul``, ``run_amd_elementwise``,
  ``run_amd_random``, the elementwise-spec families (``run_amd_matmul`` to
  ``run_amd_spec_operation``) and ``run_amd_sort`` validate and coalesce the spec, check every
  span it names lies in a live allocation (as ``MemoryContext._access`` does), build the kernel
  text from the signature (once per signature: a generic kernel is 60 KB of text), pack the AMD
  bytes and queue them on ``NvContext`` (``enqueue``) with ``nv_launch.amd_geometry``. The block is
  ``reduce_launch``'s, ``fp32_matmul_launch``'s and ``sort_launch``'s; generic and elementwise
  export none, so it is the compiled kernel's launch bound, which a byte launch must equal
  anyway. Generic, reduce and FP32 matmul are here; the other families are in the mixins this
  class inherits (``nv_elementwise_calls``, ``nv_coverage_calls``), on the lock, kernel cache
  and launch of ``nv_kernel_calls``.
* A dtype nvcc cannot compile (FP16, BF16; as sort keys too), or the elementwise INT64 ADD,
  raises ``NvUnsupportedError`` naming it; so does every other method the bridge or the
  protocol names (``nv_unsupported``). Nothing falls back to the CPU.
* Memory is pooled (``nv_memory_pool``): ``allocate`` rounds up to the card's page and takes a
  block of that size freed earlier, else maps one; ``free`` gives it back, with no card traffic
  and its mapping kept, so launches queued on it still run in call order; only ``empty_cache``
  unmaps (``NvContext.free``, which flushes first). ``close`` resets the card, which discards
  every mapping.
* One caller at a time: every public method holds one ``RLock``, as ``MemoryContext``'s do.
* Reads, writes, ``synchronize``, ``query`` and the events flush the queue first, so an event is
  always complete (token 0) when it is answered; nothing is ever captured. After a flush that
  failed every call is refused (``NvContext.usable``) until the card is reset; ``close`` still
  resets it.
"""

import threading
import warnings
from typing import TYPE_CHECKING, Final, Self

from chestnut_runtime.amd_generic import (
    AMD_GENERIC_KERNARG_SIZE,
    AmdGenericOperation,
    AmdGenericSpec,
    coalesce_generic_spec,
    generic_global_threads,
    generic_kernargs,
    generic_kernel_source,
    generic_signature,
    validate_generic_spec,
)
from chestnut_runtime.amd_matmul import (
    FP32_MATMUL_KERNARG_SIZE,
    AmdFp32MatmulSpec,
    AmdMatmulOperand,
    fp32_matmul_kernargs,
    fp32_matmul_kernel_source,
    fp32_matmul_launch,
    validate_fp32_matmul_spec,
)
from chestnut_runtime.amd_reduce import (
    AMD_REDUCE_KERNARG_SIZE,
    AmdReduceOperation,
    AmdReduceSpec,
    coalesce_reduce_spec,
    reduce_kernargs,
    reduce_kernel_source,
    reduce_launch,
    reduce_signature,
    validate_reduce_spec,
)
from chestnut_runtime.nv_boot_shared import NvCardNeedsResetError
from chestnut_runtime.nv_context import NvContext
from chestnut_runtime.nv_coverage_calls import NvCoverageCalls
from chestnut_runtime.nv_elementwise_calls import NvElementwiseCalls
from chestnut_runtime.nv_kernel_calls import Operand, locked, operand, refuse_dtypes, segment
from chestnut_runtime.nv_memory_pool import NvMemoryPool
from chestnut_runtime.nv_unsupported import Matrix, NvUnsupportedError

if TYPE_CHECKING:
    from chestnut_pci.usb_session import ReadableBuffer, WritableBuffer
    from chestnut_runtime.gpu_telemetry import DeviceTelemetry

# PyTorch's open, unlike ``MemoryContext.open``, cannot heal a card left booted in place: the
# boot refuses it, and only the refused open's reset makes it bootable again.
_REOPENED: Final = (
    "the NVIDIA card was left booted by an earlier process that did not close it: the "
    "refused open reset it, and it is being opened again"
)


def _event_token(token: int) -> None:
    if isinstance(token, bool) or not isinstance(token, int) or token != 0:
        msg = f"event token must be 0 (an event here is complete once recorded), got {token!r}"
        raise ValueError(msg)


class NvMemoryContext(NvCoverageCalls, NvElementwiseCalls):
    """The methods ``chestnut_py`` calls on a context, answered on the RTX 4090."""

    def __init__(self, context: NvContext) -> None:
        # One caller at a time, as MemoryContext: the bridge holds only the GIL, which USB I/O
        # gives up, and PyTorch runs backward on a thread of its own.
        self._lock = threading.RLock()
        self._card = context
        self._pool = NvMemoryPool(context)
        self._kernels = {}
        self._closed = False

    @classmethod
    def open(cls, *, timeout: float = 1.0) -> "NvMemoryContext":
        """Open the first dock's RTX 4090 through ``NvContext.open``, in about 23 s.

        That is the boot, about 7 s, then compute set-up, about 16 s (23.76 s in one
        recorded run of ``scripts/nv_matmul_check.py``).

        ``timeout`` is ``MemoryContext.open``'s keyword: how long a flush (up to 64 queued
        launches) waits from its doorbell for the last one's completion, in seconds: 1 s unless
        given, against 30 s for ``NvContext`` alone. A flush that runs longer, even a healthy one,
        is taken as unfinished: the context then refuses every call until it is closed, and the
        card works again only after that reset and a fresh boot. One that is not a positive,
        finite number is refused before the dock is opened (``NvContext.open``).

        A card left booted by a process that never closed it (``kill -9``, a crash,
        ``os._exit``) is refused by the first open, which resets it on its way out
        (``NvCardNeedsResetError.card_reset``); this then warns and opens it once more, at the
        cost of one more boot, as ``MemoryContext.open`` heals the AMD card. A refusal whose own
        reset or lock release failed, a second refusal and any other error are raised as they are.
        """
        try:
            return cls.on(NvContext.open(timeout=timeout))
        except NvCardNeedsResetError as refusal:
            if not refusal.card_reset:
                raise
        # Opened again outside the handler, so a second failure is not chained to the first.
        warnings.warn(_REOPENED, RuntimeWarning, stacklevel=2)
        return cls.on(NvContext.open(timeout=timeout))

    @classmethod
    def on(cls, context: NvContext) -> "NvMemoryContext":
        return cls(context)

    @property
    def device_name(self) -> str:
        return self._card.device_name  # as chestnut-smi names the card

    def __enter__(self) -> Self:
        return self

    @locked
    def __exit__(self, kind: type[BaseException] | None, *_exc: object) -> None:
        if kind is not None:  # as NvContext's: the body's error is heard, the reset not delayed
            self._card.discard()
        self.close()

    @locked
    def close(self) -> None:
        """Flush what is queued, reset the card and let it go (``NvContext.close``), once.

        Leaving a ``with`` whose body raised drops the queue instead. Nothing is unmapped first: the
        reset discards every mapping, unmapping first would cost about 64 ms a block of USB traffic
        for nothing (6.04 s for 94 blocks on the card), and a card that must be reset refuses it;
        ``empty_cache`` is what unmaps. A ``free`` of a buffer live here then does nothing, once, as
        ``MemoryContext``'s after its close.
        """
        if self._closed:
            return
        self._closed = True
        self._pool.let_go()
        self._card.close()

    # -- memory: the pool's (nv_memory_pool) ------------------------------------------------
    @locked
    def allocate(self, nbytes: int) -> int:
        self._usable()
        return self._pool.allocate(nbytes)

    @locked
    def free(self, va: int) -> None:
        if not self._closed and self._card.closed:
            # Closed under it at interpreter exit (``nv_context``): the reset took every block,
            # and PyTorch may still free a tensor before the interpreter finalizes.
            self._closed = True
            self._pool.let_go()
        if self._closed and self._pool.reclaimed(va):
            return  # live at close: the reset took it (MemoryContext's ``_reclaimed_at_exit``)
        self._usable()
        self._pool.free(va)

    @locked
    def empty_cache(self) -> None:
        """Unmap every freed block (``NvContext.free``, about 64 ms a block on the card)."""
        self._usable()
        self._pool.empty()

    @locked
    def write_va(self, va: int, data: "ReadableBuffer") -> None:
        self._usable()
        view = memoryview(data).cast("B")
        self._pool.access(va, len(view))
        self._card.write_va(va, view)

    @locked
    def read_va(self, va: int, nbytes: int) -> bytes:
        out = bytearray(nbytes)
        self.read_va_into(va, out)
        return bytes(out)

    @locked
    def read_va_into(self, va: int, buffer: "WritableBuffer") -> int:
        self._usable()
        self._pool.access(va, memoryview(buffer).nbytes)
        return self._card.read_va_into(va, buffer)

    # -- completion and events (each flushes the queue), capture, telemetry -----------------
    @locked
    def synchronize(self) -> None:
        """Run every queued launch and wait for the last; raise if the card must be reset."""
        self._usable()
        self._card.synchronize()

    @locked
    def query(self) -> bool:
        self.synchronize()  # done once flushed: "is it done" is answered by waiting
        return True

    @locked
    def record_event(self) -> int:
        self.synchronize()
        return 0

    @locked
    def event_query(self, token: int) -> bool:
        self.event_wait(token)
        return True

    @locked
    def event_wait(self, token: int) -> None:
        self._usable()
        _event_token(token)
        self._card.synchronize()

    @locked
    def is_capturing(self) -> bool:
        return False

    @locked
    def refuse_in_capture(self, call: str) -> None:
        """Nothing is ever captured here, so no call is refused for it."""
        del call

    @locked
    def read_telemetry(self) -> "DeviceTelemetry":
        self._usable()
        return self._card.read_telemetry()

    # -- kernels -------------------------------------------------------------------------------
    @locked
    def run_amd_generic(  # noqa: PLR0913, PLR0917 - MemoryContext's signature
        self,
        operation: int,
        sizes: tuple[int, ...],
        output: Operand,
        inputs: tuple[Operand | None, ...],
        scalars: tuple[int | float, int | float] = (1, 0),
        extras: tuple[int, int, int, int] = (0, 0, 0, -1),
    ) -> None:
        self._usable()
        op = AmdGenericOperation(operation)
        spec = AmdGenericSpec(
            op,
            tuple(sizes),
            operand(output),
            tuple(None if given is None else operand(given) for given in inputs),
            scalars,
            (int(extras[0]), int(extras[1]), int(extras[2]), int(extras[3])),
        )
        spans = validate_generic_spec(spec)  # zero elements: ValueError, as on the AMD path
        spec = coalesce_generic_spec(spec)
        dtypes = (spec.output.dtype, *(i.dtype for i in spec.inputs if i is not None))
        refuse_dtypes("run_amd_generic", op.name, *dtypes)
        self._access(spans)
        signature = generic_signature(spec)
        kernel, local = self._kernel(
            ("generic", signature), "generic", lambda: generic_kernel_source(signature)
        )
        args = generic_kernargs(segment(AMD_GENERIC_KERNARG_SIZE), spec)
        self._launch(kernel, args, generic_global_threads(spec), local)

    @locked
    def run_amd_reduce(  # noqa: PLR0913, PLR0917 - MemoryContext's signature
        self,
        operation: int,
        sizes: tuple[int, ...],
        output: Operand,
        source: Operand,
        extent: int,
        stride: int,
        *,
        splits: int = 1,
        out_aux_va: int = 0,
        in1_va: int = 0,
    ) -> None:
        self._usable()
        spec = AmdReduceSpec(
            AmdReduceOperation(operation),
            tuple(sizes),
            operand(output),
            operand(source),
            int(extent),
            int(stride),
            int(splits),
            int(out_aux_va),
            int(in1_va),
        )
        spans = validate_reduce_spec(spec)  # zero outputs: ValueError; an empty extent runs
        spec = coalesce_reduce_spec(spec)
        refuse_dtypes("run_amd_reduce", spec.operation.name, spec.output.dtype, spec.source.dtype)
        self._access(spans)
        signature = reduce_signature(spec)
        kernel, _bound = self._kernel(
            ("reduce", signature), "reduce_kernel", lambda: reduce_kernel_source(signature)
        )
        args = reduce_kernargs(segment(AMD_REDUCE_KERNARG_SIZE), spec)
        self._launch(kernel, args, *reduce_launch(spec))  # a block not its bound is refused

    @locked
    def run_amd_fp32_matmul(  # noqa: PLR0913 - MemoryContext's signature
        self,
        sizes: tuple[int, int, int, int],
        a: Matrix,
        b: Matrix,
        c: Matrix,
        *,
        bias_va: int = 0,
        bias_stride: int = 1,
    ) -> None:
        self._usable()
        batch, m, n, k = sizes
        operands = (AmdMatmulOperand(va, tuple(strides)) for va, strides in (a, b, c))
        spec = AmdFp32MatmulSpec(
            batch, m, n, k, *operands, bias_va=int(bias_va), bias_stride=int(bias_stride)
        )
        self._access(validate_fp32_matmul_spec(spec))  # zero sizes: ValueError
        kernel, _bound = self._kernel(("fp32_matmul",), "fp32_matmul", fp32_matmul_kernel_source)
        args = fp32_matmul_kernargs(segment(FP32_MATMUL_KERNARG_SIZE), spec)
        self._launch(kernel, args, *fp32_matmul_launch(spec))  # a block not its bound is refused


__all__ = ["NvMemoryContext", "NvUnsupportedError"]
