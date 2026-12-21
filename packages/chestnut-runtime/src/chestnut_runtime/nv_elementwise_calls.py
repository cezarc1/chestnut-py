"""``NvMemoryContext``'s elementwise family on the RTX 4090: ``amd_vector``'s one kernel text.

Each method validates with ``amd_vector``'s own operand function (zero elements: ``ValueError``,
as on the AMD path), checks each span against a live allocation, builds the kernel text for the
operation (and its spec) once, packs the AMD bytes and queues the launch (``_elementwise``).
``run_amd_elementwise`` runs every operation the AMD table gives it (ADD, MUL, RELU,
THRESHOLD_BACKWARD, SUM, SCALAR_MUL, RSQRT), in FP32 only: the FP16 and INT64 kernels the table
also allows raise ``NvUnsupportedError`` naming the operation and the dtype.

``run_amd_random`` is ``MemoryContext``'s: RANDOM_UNIFORM or RANDOM_NORMAL in FP32 into
``output_va`` from an ``AmdRandomSpec``'s seed and offset, which PyTorch's generator reserves on
the host before the call; the method keeps no state. It has no dtype: the C++ bridge refuses
any but float32 before it calls (``native/aten_ops.hpp``), so FP16 and BF16 never reach it.
``MemoryContext`` waits for a random launch unless its stream says otherwise; this one is queued
like every other, and runs before anything later in call order.
"""

import math
from typing import TYPE_CHECKING, Final

# amd_vector exposes no public elementwise functions and AMD files are not edited on this
# branch: these are the pure ones MemoryContext's own elementwise path calls (it imports
# ``_elementwise_operands``), so the bytes are the AMD path's and the kernel the one proven on
# the card. This module is the only NVIDIA one that imports them.
from chestnut_runtime.amd_vector import (
    AmdConvSpec,
    AmdElementwiseDType,
    AmdElementwiseOperation,
    AmdMatmulSpec,
    AmdRandomSpec,
    _elementwise_global_threads,
    _elementwise_kernargs,
    _elementwise_kernel_source,
    _elementwise_operands,
    _implied_element_count,
)
from chestnut_runtime.nv_kernel_calls import NvKernelCalls, locked, segment
from chestnut_runtime.nv_unsupported import NvUnsupportedError

if TYPE_CHECKING:
    # The validated operands' type, which ``_elementwise_operands`` returns: the same ruling.
    from chestnut_runtime.amd_vector import _Operands

_FP32: Final = AmdElementwiseDType.FP32
_Op = AmdElementwiseOperation
# Kernels that read input channel c for output channel c (batch norm also input position p for
# output position p); amd_vector does not check what a spec says about it. The specs whose kernel
# reads past a span its validator sized are refused here before anything is sent, and some
# whose kernel would read values not its own, as semantic (``_refuse_reads_outside``); the
# others run.
_SAME_CHANNELS: Final = frozenset(
    {_Op.MAX_POOL, _Op.AVG_POOL, _Op.MAX_POOL_WITH_INDICES, _Op.MAX_POOL_BACKWARD, _Op.BATCH_NORM}
)
_RANDOM: Final = frozenset(
    {AmdElementwiseOperation.RANDOM_UNIFORM, AmdElementwiseOperation.RANDOM_NORMAL}
)


class NvElementwiseCalls(NvKernelCalls):
    """``MemoryContext``'s elementwise methods, on the RTX 4090."""

    @locked
    def run_amd_elementwise(  # noqa: PLR0913, PLR0917 - MemoryContext's signature
        self,
        operation: AmdElementwiseOperation,
        input_a_va: int,
        input_b_va: int | None,
        output_va: int,
        element_count: int,
        alpha: float = 1.0,
        dtype: AmdElementwiseDType = _FP32,
    ) -> None:
        self._usable()
        # Zero elements: ValueError, as on the AMD path.
        # A spec operation (MATMUL, CONV2D, ...) or a random one: TypeError, as on the AMD path.
        operands = _elementwise_operands(
            operation, input_a_va, input_b_va, output_va, element_count, dtype=dtype
        )
        if dtype is not _FP32:  # FP16 (ADD, MUL, RELU) and INT64 (ADD), which the table allows
            msg = f"run_amd_elementwise {operation.name} in {dtype.value}"
            raise NvUnsupportedError(operation=msg)
        self._elementwise(operation, operands, input_a_va, output_va, element_count, alpha)

    @locked
    def run_amd_random(
        self,
        operation: AmdElementwiseOperation,
        output_va: int,
        element_count: int,
        spec: AmdRandomSpec,
    ) -> None:
        self._usable()
        if operation not in _RANDOM:  # MemoryContext's refusal, in its words
            msg = f"Random generation does not support {operation!r}"
            raise ValueError(msg)
        # The output is also the kernel's unused input, as on the AMD path. Zero elements or a
        # seed or offset that is not a u64: ValueError, as on the AMD path.
        operands = _elementwise_operands(
            operation, output_va, None, output_va, element_count, random_spec=spec
        )
        self._elementwise(
            operation, operands, output_va, output_va, element_count, 1.0, random_spec=spec
        )

    # -- the matmul-spec family: the shape in the kernel's text ------------------------------
    @locked
    def run_amd_matmul(
        self, input_a_va: int, input_b_va: int, output_va: int, spec: AmdMatmulSpec
    ) -> None:
        self._spec_operation(_Op.MATMUL, input_a_va, input_b_va, output_va, spec)

    @locked
    def run_amd_row_add(
        self,
        input_a_va: int,
        input_b_va: int,
        output_va: int,
        spec: AmdMatmulSpec,
        alpha: float = 1.0,
    ) -> None:
        self._spec_operation(_Op.ROW_ADD, input_a_va, input_b_va, output_va, spec, alpha)

    @locked
    def run_amd_column_sum(self, input_a_va: int, output_va: int, spec: AmdMatmulSpec) -> None:
        self._usable()
        spec.validate()  # MemoryContext's first check
        # The kernel adds n columns, a_stride1 apart; amd_vector sizes input a by k instead, so
        # with k < n its check would pass a kernel reading past the span. Checked here as read.
        reach = (spec.m - 1) * spec.a_stride0 + (spec.n - 1) * spec.a_stride1 + 1
        self._pool.access(input_a_va, reach * _FP32.element_size)
        self._spec_operation(_Op.COLUMN_SUM, input_a_va, None, output_va, spec)

    # -- the convolution-spec family ----------------------------------------------------------
    @locked
    def run_amd_conv2d(
        self, input_va: int, weight_va: int, output_va: int, spec: AmdConvSpec
    ) -> None:
        self._spec_operation(_Op.CONV2D, input_va, weight_va, output_va, spec)

    @locked
    def run_amd_max_pool(self, input_va: int, output_va: int, spec: AmdConvSpec) -> None:
        self._spec_operation(_Op.MAX_POOL, input_va, None, output_va, spec)

    @locked
    def run_amd_max_pool_with_indices(
        self, input_va: int, output_va: int, indices_va: int, spec: AmdConvSpec
    ) -> None:
        # The int64 indices go through input b, sized as two FP32 slots an output (AMD's table).
        self._spec_operation(_Op.MAX_POOL_WITH_INDICES, input_va, indices_va, output_va, spec)

    @locked
    def run_amd_avg_pool(self, input_va: int, output_va: int, spec: AmdConvSpec) -> None:
        self._spec_operation(_Op.AVG_POOL, input_va, None, output_va, spec)

    @locked
    def run_amd_batch_norm(
        self, input_va: int, packed_va: int, output_va: int, spec: AmdConvSpec, epsilon: float
    ) -> None:
        """Batch norm by running statistics: ``packed_va`` holds [weight | bias | mean | var]."""
        self._usable()  # a closed or broken context is heard before a bad epsilon, as elsewhere
        if not math.isfinite(epsilon) or epsilon <= 0:  # MemoryContext's refusal, in its words
            msg = f"batch-norm epsilon must be finite and positive, got {epsilon!r}"
            raise ValueError(msg)
        self._spec_operation(_Op.BATCH_NORM, input_va, packed_va, output_va, spec, epsilon)

    @locked
    def run_amd_spec_operation(  # noqa: PLR0913, PLR0917 - MemoryContext's signature
        self,
        operation: AmdElementwiseOperation,
        input_a_va: int,
        input_b_va: int | None,
        output_va: int,
        spec: AmdMatmulSpec | AmdConvSpec,
        alpha: float = 1.0,
    ) -> None:
        """Any operation whose element count its spec implies (the gradients among them)."""
        self._spec_operation(operation, input_a_va, input_b_va, output_va, spec, alpha)

    def _spec_operation(  # noqa: PLR0913, PLR0917 - MemoryContext's run_amd_spec_operation
        self,
        operation: AmdElementwiseOperation,
        input_a_va: int,
        input_b_va: int | None,
        output_va: int,
        spec: AmdMatmulSpec | AmdConvSpec,
        alpha: float = 1.0,
    ) -> None:
        """Validate as ``MemoryContext._dispatch`` with the count the spec implies, then queue."""
        self._usable()
        # A wrong spec type: TypeError; a zero or oversized dimension: ValueError; as on AMD.
        element_count = _implied_element_count(operation, spec)
        if isinstance(spec, AmdConvSpec) and operation in _SAME_CHANNELS:
            _refuse_reads_outside(operation, spec)
        matmul_spec = spec if isinstance(spec, AmdMatmulSpec) else None
        conv_spec = spec if isinstance(spec, AmdConvSpec) else None
        operands = _elementwise_operands(
            operation, input_a_va, input_b_va, output_va, element_count, matmul_spec, conv_spec
        )
        self._elementwise(
            operation,
            operands,
            input_a_va,
            output_va,
            element_count,
            alpha,
            matmul_spec=matmul_spec,
            conv_spec=conv_spec,
        )

    def _elementwise(  # noqa: PLR0913, PLR0917 - the AMD packer's fields
        self,
        operation: AmdElementwiseOperation,
        operands: "_Operands",
        input_a_va: int,
        output_va: int,
        element_count: int,
        alpha: float,
        *,
        matmul_spec: AmdMatmulSpec | None = None,
        conv_spec: AmdConvSpec | None = None,
        random_spec: AmdRandomSpec | None = None,
    ) -> None:
        """Check the validated operands' spans, then queue ``operation`` in FP32 (AMD's bytes).

        The kernel is keyed by the operation and its matmul or convolution spec: the text bakes
        the spec's shape in as ``#define`` s, so each distinct shape is one more compile (then the
        disk cache), and a repeat of one is none.
        """
        size = _FP32.element_size
        self._pool.access(input_a_va, operands.input_a_count * size)
        self._pool.access(operands.input_b_va, operands.input_b_count * size)
        self._pool.access(output_va, operands.output_count * size)
        kernel, local = self._kernel(
            ("elementwise", operation, matmul_spec, conv_spec),
            "elementwise",
            lambda: _elementwise_kernel_source(operation, matmul_spec, conv_spec, dtype=_FP32),
        )
        # The packer pads to the segment's size and checks none: 0 leaves the struct as packed,
        # nvcc's parameter block (the launch refuses any other length).
        args = _elementwise_kernargs(
            segment(0),
            input_a_va=input_a_va,
            input_b_va=operands.input_b_va,
            output_va=output_va,
            element_count=element_count,
            alpha=alpha,
            random_spec=random_spec,
        )
        self._launch(kernel, args, _elementwise_global_threads(operation, element_count), local)


def _refuse_reads_outside(operation: AmdElementwiseOperation, spec: AmdConvSpec) -> None:
    channels, inputs = spec.out_channels, spec.in_channels
    if operation is _Op.MAX_POOL_BACKWARD and channels != inputs:
        # Its kernel walks batch x in_channels planes of a gradient laid out by out_channels.
        msg = (
            f"MAX_POOL_BACKWARD reads past its gradient and indices with more input than output "
            f"channels, and is refused as semantic with fewer (with more than one image it "
            f"takes one image's gradient for another's): {spec!r}"
        )
        raise ValueError(msg)
    if operation is not _Op.MAX_POOL_BACKWARD and channels > inputs:
        what = "packed statistics" if operation is _Op.BATCH_NORM else "input"
        msg = (
            f"{operation.name} reads input channel c for output channel c: with more output than "
            f"input channels it reads past its {what}: {spec!r}"
        )
        raise ValueError(msg)
    larger = spec.output_height > spec.input_height or spec.output_width > spec.input_width
    if operation is _Op.BATCH_NORM and larger:
        # Past the span only with as many output as input channels and an output height not
        # below the input's; otherwise other rows' or planes' values: refused as semantic.
        msg = (
            "BATCH_NORM reads input position p for output position p: an output plane larger "
            f"than the input's reads outside its input plane: {spec!r}"
        )
        raise ValueError(msg)


__all__ = ["NvElementwiseCalls"]
