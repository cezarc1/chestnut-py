"""``NvMemoryContext``'s methods behind ``chestnut_py._coverage`` on the RTX 4090.

The families ``_coverage.py`` drives (sort, scan, compaction, ``im2col``, scatter) are each one
launch a call: their passes and scratch buffers are made on the PyTorch side, so a method here
does what ``MemoryContext``'s does, in its order: it validates one spec with the AMD module's
own functions (refusing what they refuse, in their words), checks its spans against live
allocations, builds the kernel text once per AMD signature, packs the AMD bytes and queues the
launch. Every dtype the AMD signature takes runs but FP16 and BF16, which are refused by name
(``nvcc`` does not compile 16-bit floats under the compatibility header).

``run_amd_sort`` runs every opcode ``MemoryContext``'s does (``SORT_LDS``, one block a row of up
to 512 keys; ``SORT_BLOCK_INIT``, ``SORT_MERGE_PASS`` and ``SORT_SCATTER_OUT``, the merge path
``_coverage._run_sort_core`` drives above 512), for FP32, INT64, INT32, UINT8 and BOOL keys, one
kernel a key dtype. FP16 and BF16 keys are refused by name: the text keeps them as 16-bit
integers and may well be portable, but no compile and check of them has been made here yet.

``run_amd_scan`` runs every scan opcode (the single-tile ``CUMSUM`` and ``CUMPROD``, coalesced as
on the AMD path, and the partial, pair and propagation passes of ``plan_scan_dispatches``);
``run_amd_compact`` both compactions (nonzero's indices and masked_select's values), after the
caller has read the count; ``run_amd_im2col`` all eight operations (unfold, fold, the two
convolution layouts, average and adaptive average pooling and their gradients), one entry a text;
``run_amd_scatter`` ``SCATTER_SRC`` and every reduction, two entries, returning before any kernel
as ``MemoryContext`` does when there is no index or no output along the dimension. Scatter's
text stores its error flag with ``__atomic_store_n``, which the compatibility header maps (its
comment says why the result is the same).
"""

from chestnut_runtime.amd_im2col import (
    AMD_IM2COL_KERNARG_SIZE,
    AmdIm2ColAnySpec,
    im2col_kernargs,
    im2col_kernel_source,
    im2col_launch,
    im2col_signature,
    validate_im2col_spec,
)
from chestnut_runtime.amd_scan import (
    AMD_COMPACT_KERNARG_SIZE,
    AMD_SCAN_KERNARG_SIZE,
    AmdCompactSpec,
    AmdScanOperation,
    AmdScanSpec,
    coalesce_scan_spec,
    compact_kernargs,
    compact_kernel_source,
    compact_launch,
    compact_signature,
    scan_kernargs,
    scan_kernel_source,
    scan_launch,
    scan_signature,
    validate_compact_spec,
    validate_scan_spec,
)
from chestnut_runtime.amd_scatter import (
    AMD_SCATTER_KERNARG_SIZE,
    AmdScatterSpec,
    scatter_kernargs,
    scatter_kernel_source,
    scatter_launch,
    scatter_signature,
    validate_scatter_spec,
)
from chestnut_runtime.amd_sort import (
    AMD_SORT_KERNARG_SIZE,
    AmdSortOperation,
    AmdSortSpec,
    coalesce_sort_spec,
    sort_kernargs,
    sort_kernel_source,
    sort_launch,
    validate_sort_spec,
)
from chestnut_runtime.nv_kernel_calls import NvKernelCalls, locked, refuse_dtypes, segment


class NvCoverageCalls(NvKernelCalls):
    """``MemoryContext``'s coverage-family methods, on the RTX 4090."""

    @locked
    def run_amd_sort(self, spec: AmdSortSpec) -> None:
        self._usable()
        spans = validate_sort_spec(spec)  # zero sizes or extent: ValueError, as on the AMD path
        if spec.operation is AmdSortOperation.SORT_LDS:
            spec = coalesce_sort_spec(spec)
        dtype = spec.source.dtype
        refuse_dtypes("run_amd_sort", spec.operation.name, dtype)
        self._access(spans)
        kernel, _bound = self._kernel(
            ("sort", dtype), "sort_kernel", lambda: sort_kernel_source(dtype)
        )
        args = sort_kernargs(segment(AMD_SORT_KERNARG_SIZE), spec)
        self._launch(kernel, args, *sort_launch(spec))  # a block not its bound is refused

    @locked
    def run_amd_scan(self, spec: AmdScanSpec) -> None:
        self._usable()
        spans = validate_scan_spec(spec)  # zero sizes or extent: ValueError, as on the AMD path
        if spec.operation in (AmdScanOperation.CUMSUM, AmdScanOperation.CUMPROD):
            spec = coalesce_scan_spec(spec)
        signature = scan_signature(spec)
        refuse_dtypes("run_amd_scan", spec.operation.name, signature.output, signature.source)
        self._access(spans)
        kernel, _bound = self._kernel(
            ("scan", signature), "scan_kernel", lambda: scan_kernel_source(signature)
        )
        args = scan_kernargs(segment(AMD_SCAN_KERNARG_SIZE), spec)
        self._launch(kernel, args, *scan_launch(spec))

    @locked
    def run_amd_compact(self, spec: AmdCompactSpec) -> None:
        # _coverage.py reads the count (the prefix's last value) before this call, flushing the
        # queued scan; MemoryContext reads nothing back here, and neither does this.
        self._usable()
        spans = validate_compact_spec(spec)  # zero sizes: ValueError, as on the AMD path
        signature = compact_signature(spec)
        refuse_dtypes(
            "run_amd_compact", spec.operation.name, signature.output, signature.source,
            signature.mask,
        )  # fmt: skip
        self._access(spans)
        kernel, _bound = self._kernel(
            ("compact", signature), "compact_kernel", lambda: compact_kernel_source(signature)
        )
        args = compact_kernargs(segment(AMD_COMPACT_KERNARG_SIZE), spec)
        self._launch(kernel, args, *compact_launch(spec))

    @locked
    def run_amd_im2col(self, spec: AmdIm2ColAnySpec) -> None:
        self._usable()
        spans = validate_im2col_spec(spec)  # no batch, channel or row: ValueError, as on AMD
        signature = im2col_signature(spec)
        refuse_dtypes("run_amd_im2col", spec.operation.name, signature.dtype, signature.in_dtype)
        self._access(spans)
        entry = f"{signature.operation.value}_kernel"  # one entry a text: im2col_kernel, ...
        kernel, _bound = self._kernel(
            ("im2col", signature), entry, lambda: im2col_kernel_source(signature)
        )
        args = im2col_kernargs(segment(AMD_IM2COL_KERNARG_SIZE), spec)
        self._launch(kernel, args, *im2col_launch(spec))

    @locked
    def run_amd_scatter(self, spec: AmdScatterSpec) -> None:
        self._usable()
        spans = validate_scatter_spec(spec)
        self._access(spans)
        if spec.index_elements == 0 or spec.dim_size == 0:
            return  # MemoryContext's early return: nothing to scatter, no kernel built
        signature = scatter_signature(spec)
        refuse_dtypes("run_amd_scatter", spec.operation.name, signature.dtype)
        # Two entries: SCATTER_SRC's, and one for every reduction (the opcode is in the bytes).
        entry = "scatter_reduce_kernel" if signature.is_reduce else "scatter_src_kernel"
        kernel, _bound = self._kernel(
            ("scatter", signature), entry, lambda: scatter_kernel_source(signature)
        )
        args = scatter_kernargs(segment(AMD_SCATTER_KERNARG_SIZE), spec)
        self._launch(kernel, args, *scatter_launch(spec))


__all__ = ["NvCoverageCalls"]
