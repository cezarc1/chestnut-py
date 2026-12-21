import functools
import math
import struct
from dataclasses import dataclass, replace
from enum import IntEnum

from chestnut_runtime.amd_compiler import AmdKernelImage, comgr_version, compile_hip, load_hsaco
from chestnut_runtime.amd_generic import AmdGenericOperand
from chestnut_runtime.amd_vector import AmdElementwiseDType, _validate_buffer_range
from chestnut_runtime.amd_vm import align_up
from chestnut_runtime.memory import MemorySpan

AMD_SCAN_MAX_RANK = 6
AMD_SCAN_LOCAL_THREADS = 256
AMD_SCAN_ITEMS_PER_THREAD = 4
AMD_SCAN_TILE_ELEMENTS = AMD_SCAN_LOCAL_THREADS * AMD_SCAN_ITEMS_PER_THREAD
AMD_SCAN_LDS_BYTES = 4096

_SCAN_KERNARG_FORMAT = "<4Q3q4I6I6q6q"
AMD_SCAN_KERNARG_SIZE = struct.calcsize(_SCAN_KERNARG_FORMAT)

AMD_COMPACT_LOCAL_THREADS = 64

_COMPACT_KERNARG_FORMAT = "<5Q4I6I6q6q"
AMD_COMPACT_KERNARG_SIZE = struct.calcsize(_COMPACT_KERNARG_FORMAT)

_U32_MAX = 0xFFFFFFFF
_MAX_SCAN_WORKGROUPS = _U32_MAX // AMD_SCAN_LOCAL_THREADS
_MAX_COMPACT_ELEMENTS = _U32_MAX & -AMD_COMPACT_LOCAL_THREADS
_WORKSPACE_ALIGN = 16
_FLOATING = frozenset(
    {AmdElementwiseDType.FP32, AmdElementwiseDType.FP16, AmdElementwiseDType.BF16}
)


class AmdScanOperation(IntEnum):
    CUMSUM = 0
    CUMSUM_PARTIAL = 1
    CUMSUM_PAIRS = 2
    CUMSUM_PAIRS_PROPAGATE = 3
    CUMSUM_PROPAGATE = 4
    CUMPROD = 5
    CUMPROD_PARTIAL = 6
    CUMPROD_PROPAGATE = 7


class AmdCompactOperation(IntEnum):
    COMPACT_VALUES = 0
    NONZERO_INDICES = 1


_PAIR_SCAN_OPS = frozenset({AmdScanOperation.CUMSUM_PAIRS, AmdScanOperation.CUMSUM_PAIRS_PROPAGATE})
_SINGLE_TILE_OPS = frozenset({AmdScanOperation.CUMSUM, AmdScanOperation.CUMPROD})
_PARTIAL_SCAN_OPS = frozenset({AmdScanOperation.CUMSUM_PARTIAL, AmdScanOperation.CUMPROD_PARTIAL})
_PROPAGATE_SCAN_OPS = frozenset(
    {
        AmdScanOperation.CUMSUM_PAIRS_PROPAGATE,
        AmdScanOperation.CUMSUM_PROPAGATE,
        AmdScanOperation.CUMPROD_PROPAGATE,
    }
)
_SUM_FAMILY_OPS = frozenset(
    {
        AmdScanOperation.CUMSUM,
        AmdScanOperation.CUMSUM_PARTIAL,
        AmdScanOperation.CUMSUM_PAIRS,
        AmdScanOperation.CUMSUM_PAIRS_PROPAGATE,
        AmdScanOperation.CUMSUM_PROPAGATE,
    }
)


@dataclass(frozen=True, slots=True)
class AmdScanSpec:
    operation: AmdScanOperation
    sizes: tuple[int, ...]
    output: AmdGenericOperand
    source: AmdGenericOperand
    scan_extent: int
    out_scan_stride: int
    in_scan_stride: int
    tile_totals_va: int = 0
    comp_va: int = 0

    @property
    def outer_elements(self) -> int:
        return math.prod(self.sizes) if self.sizes else 1

    @property
    def num_tiles(self) -> int:
        return (self.scan_extent + AMD_SCAN_TILE_ELEMENTS - 1) // AMD_SCAN_TILE_ELEMENTS

    @property
    def workgroups(self) -> int:
        return self.outer_elements * self.num_tiles


@dataclass(frozen=True, slots=True)
class AmdScanWorkspace:
    work_bytes: int
    spine_level_bytes: tuple[int, ...]
    comp_bytes: int = 0

    @property
    def total_bytes(self) -> int:
        total = 0
        if self.work_bytes > 0:
            total += align_up(self.work_bytes, _WORKSPACE_ALIGN)
        for level_bytes in self.spine_level_bytes:
            total += align_up(level_bytes, _WORKSPACE_ALIGN)
        if self.comp_bytes > 0:
            total += align_up(self.comp_bytes, _WORKSPACE_ALIGN)
        return total


@dataclass(frozen=True, slots=True)
class AmdCompactSpec:
    operation: AmdCompactOperation
    sizes: tuple[int, ...]
    out_va: int
    out_dtype: AmdElementwiseDType
    source: AmdGenericOperand
    prefix_va: int
    mask: AmdGenericOperand | None = None
    max_rows: int | None = None

    @property
    def element_count(self) -> int:
        return math.prod(self.sizes) if self.sizes else 1

    @property
    def effective_max_rows(self) -> int:
        return self.element_count if self.max_rows is None else self.max_rows

    @property
    def output_elements(self) -> int:
        if self.operation is AmdCompactOperation.COMPACT_VALUES:
            return self.effective_max_rows
        return self.effective_max_rows * len(self.sizes)


@dataclass(frozen=True, slots=True)
class ScanSignature:
    output: AmdElementwiseDType
    source: AmdElementwiseDType
    compute: AmdElementwiseDType


@dataclass(frozen=True, slots=True)
class CompactSignature:
    output: AmdElementwiseDType
    source: AmdElementwiseDType
    mask: AmdElementwiseDType


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _span(sizes: tuple[int, ...], strides: tuple[int, ...]) -> int:
    return 1 + sum((size - 1) * stride for size, stride in zip(sizes, strides, strict=True))


def scan_compute_dtype(spec: AmdScanSpec) -> AmdElementwiseDType:
    if spec.operation in _PAIR_SCAN_OPS:
        return AmdElementwiseDType.FP32
    if spec.source.dtype in _FLOATING or spec.output.dtype in _FLOATING:
        return AmdElementwiseDType.FP32
    return AmdElementwiseDType.INT64


def scan_needs_work_buffer(spec: AmdScanSpec) -> bool:
    compute_dt = scan_compute_dtype(spec)
    if compute_dt is AmdElementwiseDType.FP32:
        return spec.output.dtype is not AmdElementwiseDType.FP32
    return spec.output.dtype is AmdElementwiseDType.BOOL


def _check_operand(label: str, name: str, operand: AmdGenericOperand, rank: int) -> None:
    if not isinstance(operand, AmdGenericOperand):
        msg = f"{label} {name} must be an AmdGenericOperand, got {operand!r}"
        raise TypeError(msg)
    if not isinstance(operand.dtype, AmdElementwiseDType):
        msg = f"{label} {name} has unsupported dtype {operand.dtype!r}"
        raise TypeError(msg)
    if len(operand.strides) != rank or not all(
        _is_int(stride) and 0 <= stride <= _U32_MAX for stride in operand.strides
    ):
        msg = f"{label} {name} needs {rank} nonnegative u32 strides, got {operand.strides!r}"
        raise ValueError(msg)


def _check_scan_output_layout(spec: AmdScanSpec) -> None:
    dims_with_strides = [
        *zip(spec.sizes, spec.output.strides, strict=True),
        (spec.scan_extent, spec.out_scan_stride),
    ]
    for size, stride in dims_with_strides:
        if size > 1 and stride == 0:
            msg = "scan output must not overlap itself through a zero stride"
            raise ValueError(msg)
    ordered = sorted((stride, size) for size, stride in dims_with_strides if size > 1)
    span = 2 if spec.operation in _PAIR_SCAN_OPS else 1
    for stride, size in ordered:
        if stride < span:
            msg = (
                f"scan output overlaps itself with outer strides {spec.output.strides!r} "
                f"and scan stride {spec.out_scan_stride}"
            )
            raise ValueError(msg)
        span = stride * (size - 1) + span


def _check_scan_shape(spec: AmdScanSpec) -> None:
    if not isinstance(spec, AmdScanSpec):
        msg = f"spec must be an AmdScanSpec, got {spec!r}"
        raise TypeError(msg)
    if not isinstance(spec.operation, AmdScanOperation):
        msg = f"Unsupported scan operation: {spec.operation!r}"
        raise TypeError(msg)
    rank = len(spec.sizes)
    if rank > AMD_SCAN_MAX_RANK:
        msg = f"scan supports outer rank <= {AMD_SCAN_MAX_RANK}, got {rank}"
        raise ValueError(msg)
    if not all(_is_int(size) and 0 < size <= _U32_MAX for size in spec.sizes):
        msg = f"scan sizes must be positive u32 values, got {spec.sizes!r}"
        raise ValueError(msg)
    if not _is_int(spec.scan_extent) or not 0 < spec.scan_extent <= _U32_MAX:
        msg = f"scan_extent must be a positive u32 value, got {spec.scan_extent!r}"
        raise ValueError(msg)
    for field_name, stride in (
        ("out_scan_stride", spec.out_scan_stride),
        ("in_scan_stride", spec.in_scan_stride),
    ):
        if not _is_int(stride) or not 0 <= stride <= _U32_MAX:
            msg = f"{field_name} must be a nonnegative u32 value, got {stride!r}"
            raise ValueError(msg)
    if spec.workgroups > _MAX_SCAN_WORKGROUPS:
        msg = f"scan needs {spec.workgroups} workgroups; limit {_MAX_SCAN_WORKGROUPS}"
        raise ValueError(msg)


def _check_scan_comp_constraints(spec: AmdScanSpec) -> None:
    if spec.comp_va == 0:
        return
    op = spec.operation
    if op not in {AmdScanOperation.CUMSUM_PARTIAL, AmdScanOperation.CUMSUM_PROPAGATE}:
        msg = f"comp_va is supported only for CUMSUM_PARTIAL/CUMSUM_PROPAGATE, got {op.name}"
        raise ValueError(msg)
    if scan_compute_dtype(spec) is not AmdElementwiseDType.FP32:
        msg = "comp_va requires floating-point CUMSUM"
        raise ValueError(msg)
    stage_dt = spec.output.dtype if op is AmdScanOperation.CUMSUM_PARTIAL else spec.source.dtype
    if stage_dt is not AmdElementwiseDType.FP32:
        msg = "comp_va requires an FP32 partial value operand"
        raise ValueError(msg)


def _check_scan_constraints(spec: AmdScanSpec) -> None:
    op = spec.operation
    if op in _SINGLE_TILE_OPS:
        if spec.scan_extent > AMD_SCAN_TILE_ELEMENTS:
            msg = (
                f"{op.name} covers at most {AMD_SCAN_TILE_ELEMENTS} elements; "
                f"use plan_scan_dispatches for scan_extent={spec.scan_extent}"
            )
            raise ValueError(msg)
        if spec.tile_totals_va != 0 or spec.comp_va != 0:
            msg = f"{op.name} requires tile_totals_va=0 and comp_va=0"
            raise ValueError(msg)
    elif (op in _PARTIAL_SCAN_OPS or op in _PROPAGATE_SCAN_OPS) and spec.tile_totals_va == 0:
        msg = f"{op.name} requires a nonzero tile_totals_va"
        raise ValueError(msg)
    elif (
        op is AmdScanOperation.CUMSUM_PAIRS
        and spec.tile_totals_va == 0
        and spec.scan_extent > AMD_SCAN_TILE_ELEMENTS
    ):
        msg = (
            f"CUMSUM_PAIRS without tile_totals_va covers at most {AMD_SCAN_TILE_ELEMENTS} pairs, "
            f"got {spec.scan_extent}"
        )
        raise ValueError(msg)

    if op in _PAIR_SCAN_OPS and (
        spec.output.dtype is not AmdElementwiseDType.FP32
        or spec.source.dtype is not AmdElementwiseDType.FP32
    ):
        msg = f"{op.name} requires FP32 pair input and output operands"
        raise ValueError(msg)
    _check_scan_comp_constraints(spec)


def _tile_totals_span(spec: AmdScanSpec) -> MemorySpan:
    op = spec.operation
    compute_dt = scan_compute_dtype(spec)
    is_pair = compute_dt is AmdElementwiseDType.FP32 and op in _SUM_FAMILY_OPS
    factor = 2 if is_pair else 1
    elems = spec.outer_elements * spec.num_tiles * factor
    elem_size = compute_dt.element_size
    _validate_buffer_range("tile_totals", spec.tile_totals_va, elems, elem_size)
    return MemorySpan(spec.tile_totals_va, elems * elem_size)


def validate_scan_spec(spec: AmdScanSpec) -> tuple[MemorySpan, ...]:
    _check_scan_shape(spec)
    rank = len(spec.sizes)
    _check_operand("scan", "output", spec.output, rank)
    _check_operand("scan", "source", spec.source, rank)
    _check_scan_constraints(spec)
    _check_scan_output_layout(spec)

    pair_extra = 1 if spec.operation in _PAIR_SCAN_OPS else 0
    out_elems = (
        _span(spec.sizes, spec.output.strides)
        + (spec.scan_extent - 1) * spec.out_scan_stride
        + pair_extra
    )
    in_elems = (
        _span(spec.sizes, spec.source.strides)
        + (spec.scan_extent - 1) * spec.in_scan_stride
        + pair_extra
    )
    _validate_buffer_range("output", spec.output.va, out_elems, spec.output.dtype.element_size)
    _validate_buffer_range("source", spec.source.va, in_elems, spec.source.dtype.element_size)
    out_span = MemorySpan(spec.output.va, out_elems * spec.output.dtype.element_size)
    in_span = MemorySpan(spec.source.va, in_elems * spec.source.dtype.element_size)

    if out_span.overlaps(in_span):
        exact_in_place = (
            spec.output.va == spec.source.va
            and spec.output.dtype is spec.source.dtype
            and spec.output.strides == spec.source.strides
            and spec.out_scan_stride == spec.in_scan_stride
        )
        if not exact_in_place:
            msg = "scan output overlaps source; only exact in-place reuse is allowed"
            raise ValueError(msg)

    aux_spans: list[MemorySpan] = []
    if spec.tile_totals_va != 0:
        tt_span = _tile_totals_span(spec)
        if tt_span.overlaps(out_span) or tt_span.overlaps(in_span):
            msg = "scan tile_totals buffer must not overlap output or source"
            raise ValueError(msg)
        aux_spans.append(tt_span)
    if spec.comp_va != 0:
        comp_elems = spec.outer_elements * spec.scan_extent
        _validate_buffer_range("comp", spec.comp_va, comp_elems, 4)
        comp_span = MemorySpan(spec.comp_va, comp_elems * 4)
        if comp_span.overlaps(out_span) or comp_span.overlaps(in_span):
            msg = "scan comp buffer must not overlap output or source"
            raise ValueError(msg)
        for prev_span in aux_spans:
            if comp_span.overlaps(prev_span):
                msg = "scan comp buffer must not overlap tile_totals"
                raise ValueError(msg)
        aux_spans.append(comp_span)
    return (out_span, in_span, *aux_spans)


def coalesce_scan_spec(spec: AmdScanSpec) -> AmdScanSpec:
    keep = [dim for dim, size in enumerate(spec.sizes) if size != 1]
    sizes = [spec.sizes[dim] for dim in keep]
    out_strides = [spec.output.strides[dim] for dim in keep]
    in_strides = [spec.source.strides[dim] for dim in keep]
    dim = len(sizes) - 1
    while dim > 0:
        in_ok = in_strides[dim - 1] == in_strides[dim] * sizes[dim]
        out_ok = out_strides[dim - 1] == out_strides[dim] * sizes[dim]
        if in_ok and out_ok:
            sizes[dim - 1] *= sizes[dim]
            del sizes[dim]
            in_strides[dim - 1] = in_strides[dim]
            del in_strides[dim]
            out_strides[dim - 1] = out_strides[dim]
            del out_strides[dim]
        dim -= 1
    return replace(
        spec,
        sizes=tuple(sizes),
        output=replace(spec.output, strides=tuple(out_strides)),
        source=replace(spec.source, strides=tuple(in_strides)),
    )


def _row_major_outer_strides(sizes: tuple[int, ...], inner_extent: int) -> tuple[int, ...]:
    strides: list[int] = []
    running = inner_extent
    for size in reversed(sizes):
        strides.append(running)
        running *= size
    return tuple(reversed(strides))


def _check_top_level_scan_request(spec: AmdScanSpec) -> AmdScanSpec:
    if not isinstance(spec, AmdScanSpec):
        msg = f"spec must be an AmdScanSpec, got {spec!r}"
        raise TypeError(msg)
    if spec.operation not in _SINGLE_TILE_OPS:
        msg = f"Pipeline planning requires CUMSUM or CUMPROD, got {spec.operation!r}"
        raise ValueError(msg)
    if spec.tile_totals_va != 0 or spec.comp_va != 0:
        msg = "Top-level scan spec must leave tile_totals_va=0 and comp_va=0"
        raise ValueError(msg)
    _check_scan_shape(spec)
    rank = len(spec.sizes)
    _check_operand("scan", "output", spec.output, rank)
    _check_operand("scan", "source", spec.source, rank)
    _check_scan_output_layout(spec)

    out_elems = (
        _span(spec.sizes, spec.output.strides) + (spec.scan_extent - 1) * spec.out_scan_stride
    )
    in_elems = _span(spec.sizes, spec.source.strides) + (spec.scan_extent - 1) * spec.in_scan_stride
    _validate_buffer_range("output", spec.output.va, out_elems, spec.output.dtype.element_size)
    _validate_buffer_range("source", spec.source.va, in_elems, spec.source.dtype.element_size)
    out_span = MemorySpan(spec.output.va, out_elems * spec.output.dtype.element_size)
    in_span = MemorySpan(spec.source.va, in_elems * spec.source.dtype.element_size)
    if out_span.overlaps(in_span):
        exact_in_place = (
            spec.output.va == spec.source.va
            and spec.output.dtype is spec.source.dtype
            and spec.output.strides == spec.source.strides
            and spec.out_scan_stride == spec.in_scan_stride
        )
        if not exact_in_place:
            msg = "scan output overlaps source; only exact in-place reuse is allowed"
            raise ValueError(msg)
    return coalesce_scan_spec(spec)


def plan_scan_workspace(
    spec: AmdScanSpec,
    *,
    use_comp_buffer: bool = False,
) -> AmdScanWorkspace:
    merged = _check_top_level_scan_request(spec)
    if merged.scan_extent <= AMD_SCAN_TILE_ELEMENTS:
        return AmdScanWorkspace(work_bytes=0, spine_level_bytes=(), comp_bytes=0)

    compute_dt = scan_compute_dtype(merged)
    is_float_sum = (
        merged.operation is AmdScanOperation.CUMSUM and compute_dt is AmdElementwiseDType.FP32
    )
    outer = merged.outer_elements
    needs_work = scan_needs_work_buffer(merged)
    work_bytes = outer * merged.scan_extent * compute_dt.element_size if needs_work else 0
    comp_bytes = outer * merged.scan_extent * 4 if (use_comp_buffer and is_float_sum) else 0

    entry_bytes = 8 if is_float_sum else compute_dt.element_size
    levels: list[int] = []
    tiles = merged.num_tiles
    while True:
        levels.append(outer * tiles * entry_bytes)
        if tiles <= AMD_SCAN_TILE_ELEMENTS:
            break
        tiles = (tiles + AMD_SCAN_TILE_ELEMENTS - 1) // AMD_SCAN_TILE_ELEMENTS
    return AmdScanWorkspace(
        work_bytes=work_bytes,
        spine_level_bytes=tuple(levels),
        comp_bytes=comp_bytes,
    )


@dataclass(frozen=True, slots=True)
class _SpinePlanContext:
    is_sum: bool
    compute_dt: AmdElementwiseDType
    outer_elements: int
    spine_vas: tuple[int, ...]
    spine_extents: tuple[int, ...]


def _plan_spine_dispatches(ctx: _SpinePlanContext, level: int) -> list[AmdScanSpec]:
    extent = ctx.spine_extents[level]
    va = ctx.spine_vas[level]
    is_float_sum = ctx.is_sum and ctx.compute_dt is AmdElementwiseDType.FP32
    step = 2 if is_float_sum else 1
    sizes = (ctx.outer_elements,) if ctx.outer_elements > 1 else ()
    strides = (extent * step,) if ctx.outer_elements > 1 else ()
    operand = AmdGenericOperand(va, ctx.compute_dt, strides)

    if extent <= AMD_SCAN_TILE_ELEMENTS:
        single_op = (
            AmdScanOperation.CUMSUM_PAIRS
            if is_float_sum
            else (AmdScanOperation.CUMSUM if ctx.is_sum else AmdScanOperation.CUMPROD)
        )
        return [
            AmdScanSpec(
                operation=single_op,
                sizes=sizes,
                output=operand,
                source=operand,
                scan_extent=extent,
                out_scan_stride=step,
                in_scan_stride=step,
            )
        ]

    next_va = ctx.spine_vas[level + 1]
    partial_op = (
        AmdScanOperation.CUMSUM_PAIRS
        if is_float_sum
        else (AmdScanOperation.CUMSUM_PARTIAL if ctx.is_sum else AmdScanOperation.CUMPROD_PARTIAL)
    )
    prop_op = (
        AmdScanOperation.CUMSUM_PAIRS_PROPAGATE
        if is_float_sum
        else (
            AmdScanOperation.CUMSUM_PROPAGATE if ctx.is_sum else AmdScanOperation.CUMPROD_PROPAGATE
        )
    )
    partial_spec = AmdScanSpec(
        operation=partial_op,
        sizes=sizes,
        output=operand,
        source=operand,
        scan_extent=extent,
        out_scan_stride=step,
        in_scan_stride=step,
        tile_totals_va=next_va,
    )
    inner = _plan_spine_dispatches(ctx, level + 1)
    prop_spec = AmdScanSpec(
        operation=prop_op,
        sizes=sizes,
        output=operand,
        source=operand,
        scan_extent=extent,
        out_scan_stride=step,
        in_scan_stride=step,
        tile_totals_va=next_va,
    )
    return [partial_spec, *inner, prop_spec]


def plan_scan_dispatches(
    spec: AmdScanSpec,
    workspace_va: int = 0,
    *,
    use_comp_buffer: bool = False,
) -> tuple[AmdScanSpec, ...]:
    merged = _check_top_level_scan_request(spec)
    workspace = plan_scan_workspace(merged, use_comp_buffer=use_comp_buffer)
    if merged.scan_extent <= AMD_SCAN_TILE_ELEMENTS:
        validate_scan_spec(merged)
        return (merged,)

    if not _is_int(workspace_va) or workspace_va == 0:
        msg = (
            f"Multi-tile scan (scan_extent={merged.scan_extent}) requires a valid workspace_va "
            f"of at least {workspace.total_bytes} bytes"
        )
        raise ValueError(msg)
    _validate_buffer_range("workspace", workspace_va, workspace.total_bytes, 1)

    cursor = align_up(workspace_va, _WORKSPACE_ALIGN)
    compute_dt = scan_compute_dtype(merged)
    is_sum = merged.operation is AmdScanOperation.CUMSUM
    if workspace.work_bytes > 0:
        work_va = cursor
        cursor += align_up(workspace.work_bytes, _WORKSPACE_ALIGN)
        work_strides = _row_major_outer_strides(merged.sizes, merged.scan_extent)
        work_op = AmdGenericOperand(work_va, compute_dt, work_strides)
        work_scan_stride = 1
    else:
        work_op = merged.output
        work_scan_stride = merged.out_scan_stride

    spine_vas: list[int] = []
    spine_extents: list[int] = []
    tiles = merged.num_tiles
    for level_bytes in workspace.spine_level_bytes:
        spine_vas.append(cursor)
        spine_extents.append(tiles)
        cursor += align_up(level_bytes, _WORKSPACE_ALIGN)
        tiles = (tiles + AMD_SCAN_TILE_ELEMENTS - 1) // AMD_SCAN_TILE_ELEMENTS

    comp_va = 0
    if workspace.comp_bytes > 0:
        comp_va = cursor

    stage1 = AmdScanSpec(
        operation=AmdScanOperation.CUMSUM_PARTIAL if is_sum else AmdScanOperation.CUMPROD_PARTIAL,
        sizes=merged.sizes,
        output=work_op,
        source=merged.source,
        scan_extent=merged.scan_extent,
        out_scan_stride=work_scan_stride,
        in_scan_stride=merged.in_scan_stride,
        tile_totals_va=spine_vas[0],
        comp_va=comp_va,
    )
    spine_ctx = _SpinePlanContext(
        is_sum=is_sum,
        compute_dt=compute_dt,
        outer_elements=merged.outer_elements,
        spine_vas=tuple(spine_vas),
        spine_extents=tuple(spine_extents),
    )
    spine_dispatches = _plan_spine_dispatches(spine_ctx, 0)
    stage3 = AmdScanSpec(
        operation=(
            AmdScanOperation.CUMSUM_PROPAGATE if is_sum else AmdScanOperation.CUMPROD_PROPAGATE
        ),
        sizes=merged.sizes,
        output=merged.output,
        source=work_op,
        scan_extent=merged.scan_extent,
        out_scan_stride=merged.out_scan_stride,
        in_scan_stride=work_scan_stride,
        tile_totals_va=spine_vas[0],
        comp_va=comp_va,
    )
    plan = (stage1, *spine_dispatches, stage3)
    for step_spec in plan:
        validate_scan_spec(step_spec)
    return plan


def _check_compact_shape(spec: AmdCompactSpec) -> None:
    if not isinstance(spec, AmdCompactSpec):
        msg = f"spec must be an AmdCompactSpec, got {spec!r}"
        raise TypeError(msg)
    if not isinstance(spec.operation, AmdCompactOperation):
        msg = f"Unsupported compact operation: {spec.operation!r}"
        raise TypeError(msg)
    if not isinstance(spec.out_dtype, AmdElementwiseDType):
        msg = f"compact out_dtype must be an AmdElementwiseDType, got {spec.out_dtype!r}"
        raise TypeError(msg)
    rank = len(spec.sizes)
    if rank > AMD_SCAN_MAX_RANK:
        msg = f"compact supports rank <= {AMD_SCAN_MAX_RANK}, got {rank}"
        raise ValueError(msg)
    if not all(_is_int(size) and 0 < size <= _U32_MAX for size in spec.sizes):
        msg = f"compact sizes must be positive u32 values, got {spec.sizes!r}"
        raise ValueError(msg)
    if spec.element_count > _MAX_COMPACT_ELEMENTS:
        msg = f"compact has {spec.element_count} elements; limit {_MAX_COMPACT_ELEMENTS}"
        raise ValueError(msg)
    if spec.max_rows is not None and (
        not _is_int(spec.max_rows) or not 0 <= spec.max_rows <= spec.element_count
    ):
        msg = f"compact max_rows must be in 0..{spec.element_count}, got {spec.max_rows!r}"
        raise ValueError(msg)


def _check_compact_operands(spec: AmdCompactSpec) -> None:
    rank = len(spec.sizes)
    _check_operand("compact", "source", spec.source, rank)
    if spec.operation is AmdCompactOperation.COMPACT_VALUES:
        if spec.mask is None:
            msg = "COMPACT_VALUES requires a mask operand"
            raise ValueError(msg)
        _check_operand("compact", "mask", spec.mask, rank)
        if spec.out_dtype is not spec.source.dtype:
            msg = (
                f"COMPACT_VALUES out_dtype ({spec.out_dtype}) must match "
                f"source dtype ({spec.source.dtype})"
            )
            raise ValueError(msg)
        return
    if spec.mask is not None:
        msg = "NONZERO_INDICES does not take a separate mask operand"
        raise ValueError(msg)
    if spec.out_dtype is not AmdElementwiseDType.INT64:
        msg = f"NONZERO_INDICES requires INT64 output, got {spec.out_dtype}"
        raise ValueError(msg)


def validate_compact_spec(spec: AmdCompactSpec) -> tuple[MemorySpan, ...]:
    _check_compact_shape(spec)
    _check_compact_operands(spec)

    out_elems = spec.output_elements
    _validate_buffer_range("output", spec.out_va, out_elems, spec.out_dtype.element_size)
    out_span = MemorySpan(spec.out_va, out_elems * spec.out_dtype.element_size)

    src_elems = _span(spec.sizes, spec.source.strides)
    _validate_buffer_range("source", spec.source.va, src_elems, spec.source.dtype.element_size)
    src_span = MemorySpan(spec.source.va, src_elems * spec.source.dtype.element_size)

    _validate_buffer_range("prefix", spec.prefix_va, spec.element_count, 8)
    prefix_span = MemorySpan(spec.prefix_va, spec.element_count * 8)

    in_spans: list[MemorySpan] = [src_span, prefix_span]
    if spec.mask is not None:
        mask_elems = _span(spec.sizes, spec.mask.strides)
        _validate_buffer_range("mask", spec.mask.va, mask_elems, spec.mask.dtype.element_size)
        in_spans.append(MemorySpan(spec.mask.va, mask_elems * spec.mask.dtype.element_size))

    for in_span in in_spans:
        if out_span.overlaps(in_span):
            msg = "compact output must not overlap source, prefix, or mask"
            raise ValueError(msg)
    return (out_span, *in_spans)


_SCAN_SOURCE = r"""
#include "chestnut_common.hip.h"

#define AMD_SCAN_MAX_RANK 6
#define AMD_SCAN_BLOCK 256
#define AMD_SCAN_ITEMS 4
#define AMD_SCAN_TILE 1024

struct ChestnutScanArgs {
  unsigned long long out;
  unsigned long long in0;
  unsigned long long tile_totals;
  unsigned long long comp_va;
  long long scan_extent;
  long long out_scan_stride;
  long long in_scan_stride;
  unsigned int outer_elements;
  unsigned int num_tiles;
  unsigned int rank;
  unsigned int opcode;
  unsigned int sizes[AMD_SCAN_MAX_RANK];
  long long out_strides[AMD_SCAN_MAX_RANK];
  long long in_strides[AMD_SCAN_MAX_RANK];
};

typedef AMD_SCAN_COMPUTE_TYPE compute_t;
typedef AMD_SCAN_OUT_TYPE out_t;
typedef AMD_SCAN_IN0_TYPE in0_t;

#if AMD_SCAN_IS_FLOAT
static __attribute__((device, always_inline)) inline void neumaier_combine(
    float &s0, float &c0, float s1, float c1) {
#pragma clang fp contract(off)
  chestnut_neumaier_add(s0, c0, s1);
  chestnut_neumaier_add(s0, c0, c1);
}

static __attribute__((device, always_inline)) inline void store_scan_out(
    out_t* out_ptr, long long dst, float val) {
#if AMD_SCAN_OUT_BOOL
  out_ptr[dst] = (out_t)(val != 0.0f ? 1U : 0U);
#elif AMD_SCAN_OUT_UINT8
  out_ptr[dst] = chestnut_to_u8(val);
#elif AMD_SCAN_OUT_INT32
  out_ptr[dst] = chestnut_to_i32(val);
#elif AMD_SCAN_OUT_INT64
  out_ptr[dst] = chestnut_to_i64(val);
#else
  out_ptr[dst] = (out_t)val;
#endif
}

static __attribute__((device, always_inline)) inline void emit_float_sum_step(
    out_t* out_ptr,
    float* comp_out,
    long long out_base,
    long long out_step,
    long long comp_row,
    long long k,
    bool write_comp,
    float &ps,
    float &pc,
    float x) {
  chestnut_neumaier_add(ps, pc, x);
  if (write_comp) {
    store_scan_out(out_ptr, out_base + k * out_step, ps);
    comp_out[comp_row + k] = pc;
  } else {
    float total = __builtin_isfinite(ps) ? (ps + pc) : ps;
    store_scan_out(out_ptr, out_base + k * out_step, total);
  }
}
#else
static __attribute__((device, always_inline)) inline void store_scan_out(
    out_t* out_ptr, long long dst, long long val) {
#if AMD_SCAN_OUT_BOOL
  out_ptr[dst] = (out_t)(val != 0LL ? 1U : 0U);
#else
  out_ptr[dst] = (out_t)val;
#endif
}
#endif

extern "C" __attribute__((global, amdgpu_flat_work_group_size(AMD_SCAN_BLOCK, AMD_SCAN_BLOCK)))
void scan_kernel(ChestnutScanArgs args) {
#if AMD_SCAN_IS_FLOAT
  __attribute__((shared, aligned(16))) float lds_s[2][AMD_SCAN_BLOCK];
  __attribute__((shared, aligned(16))) float lds_c[2][AMD_SCAN_BLOCK];
#else
  __attribute__((shared, aligned(16))) long long lds_v[2][AMD_SCAN_BLOCK];
#endif

  const unsigned int tid = __builtin_amdgcn_workitem_id_x();
  const unsigned int wg = __builtin_amdgcn_workgroup_id_x();
  const unsigned int outer_idx = wg / args.num_tiles;
  const unsigned int tile_idx = wg % args.num_tiles;
  if (outer_idx >= args.outer_elements) return;

  unsigned int rem = outer_idx;
  long long out_base = 0LL;
  long long in_base = 0LL;
#pragma unroll
  for (int d = AMD_SCAN_MAX_RANK - 1; d >= 0; --d) {
    if (d < (int)args.rank) {
      unsigned int sz = args.sizes[d];
      long long coord = (long long)(rem % sz);
      rem /= sz;
      out_base += coord * args.out_strides[d];
      in_base += coord * args.in_strides[d];
    }
  }

  const long long extent = args.scan_extent;
  const long long out_step = args.out_scan_stride;
  const long long in_step = args.in_scan_stride;
  const long long k0 = (long long)tile_idx * (long long)AMD_SCAN_TILE +
                       (long long)tid * (long long)AMD_SCAN_ITEMS;
  const long long k1 = k0 + 1LL;
  const long long k2 = k0 + 2LL;
  const long long k3 = k0 + 3LL;
  const in0_t* in0 = (const in0_t*)args.in0;
  out_t* out_ptr = (out_t*)args.out;

  if (args.opcode == 0U || args.opcode == 1U) {
#if AMD_SCAN_IS_FLOAT
    const float x0 = (k0 < extent) ? (float)in0[in_base + k0 * in_step] : 0.0f;
    const float x1 = (k1 < extent) ? (float)in0[in_base + k1 * in_step] : 0.0f;
    const float x2 = (k2 < extent) ? (float)in0[in_base + k2 * in_step] : 0.0f;
    const float x3 = (k3 < extent) ? (float)in0[in_base + k3 * in_step] : 0.0f;
    float ts = 0.0f;
    float tc = 0.0f;
    if (k0 < extent) chestnut_neumaier_add(ts, tc, x0);
    if (k1 < extent) chestnut_neumaier_add(ts, tc, x1);
    if (k2 < extent) chestnut_neumaier_add(ts, tc, x2);
    if (k3 < extent) chestnut_neumaier_add(ts, tc, x3);
    lds_s[0][tid] = ts;
    lds_c[0][tid] = tc;
    chestnut_sync_wg();
    unsigned int cur = 0U;
    for (unsigned int offset = 1U; offset < AMD_SCAN_BLOCK; offset <<= 1) {
      unsigned int nxt = cur ^ 1U;
      float sv = lds_s[cur][tid];
      float cv = lds_c[cur][tid];
      if (tid >= offset) {
        float sl = lds_s[cur][tid - offset];
        float cl = lds_c[cur][tid - offset];
        neumaier_combine(sl, cl, sv, cv);
        sv = sl;
        cv = cl;
      }
      lds_s[nxt][tid] = sv;
      lds_c[nxt][tid] = cv;
      cur = nxt;
      chestnut_sync_wg();
    }
    float ps = (tid > 0U) ? lds_s[cur][tid - 1U] : 0.0f;
    float pc = (tid > 0U) ? lds_c[cur][tid - 1U] : 0.0f;
    const bool write_comp = (args.opcode == 1U && args.comp_va != 0ULL);
    float* comp_out = (float*)args.comp_va;
    const long long comp_row = (long long)outer_idx * extent;
    if (k0 < extent) {
      emit_float_sum_step(
          out_ptr, comp_out, out_base, out_step, comp_row, k0, write_comp, ps, pc, x0);
    }
    if (k1 < extent) {
      emit_float_sum_step(
          out_ptr, comp_out, out_base, out_step, comp_row, k1, write_comp, ps, pc, x1);
    }
    if (k2 < extent) {
      emit_float_sum_step(
          out_ptr, comp_out, out_base, out_step, comp_row, k2, write_comp, ps, pc, x2);
    }
    if (k3 < extent) {
      emit_float_sum_step(
          out_ptr, comp_out, out_base, out_step, comp_row, k3, write_comp, ps, pc, x3);
    }
    if (args.opcode == 1U && tid == (AMD_SCAN_BLOCK - 1U)) {
      float* tt = (float*)args.tile_totals;
      long long t_off = ((long long)outer_idx * (long long)args.num_tiles +
                         (long long)tile_idx) * 2LL;
      tt[t_off] = lds_s[cur][AMD_SCAN_BLOCK - 1U];
      tt[t_off + 1LL] = lds_c[cur][AMD_SCAN_BLOCK - 1U];
    }
#else
    const long long x0 = (k0 < extent) ? (long long)in0[in_base + k0 * in_step] : 0LL;
    const long long x1 = (k1 < extent) ? (long long)in0[in_base + k1 * in_step] : 0LL;
    const long long x2 = (k2 < extent) ? (long long)in0[in_base + k2 * in_step] : 0LL;
    const long long x3 = (k3 < extent) ? (long long)in0[in_base + k3 * in_step] : 0LL;
    long long tv = 0LL;
    if (k0 < extent) tv = chestnut_i64_add(tv, x0);
    if (k1 < extent) tv = chestnut_i64_add(tv, x1);
    if (k2 < extent) tv = chestnut_i64_add(tv, x2);
    if (k3 < extent) tv = chestnut_i64_add(tv, x3);
    lds_v[0][tid] = tv;
    chestnut_sync_wg();
    unsigned int cur = 0U;
    for (unsigned int offset = 1U; offset < AMD_SCAN_BLOCK; offset <<= 1) {
      unsigned int nxt = cur ^ 1U;
      long long vv = lds_v[cur][tid];
      if (tid >= offset) {
        vv = chestnut_i64_add(lds_v[cur][tid - offset], vv);
      }
      lds_v[nxt][tid] = vv;
      cur = nxt;
      chestnut_sync_wg();
    }
    long long pv = (tid > 0U) ? lds_v[cur][tid - 1U] : 0LL;
    if (k0 < extent) {
      pv = chestnut_i64_add(pv, x0);
      store_scan_out(out_ptr, out_base + k0 * out_step, pv);
    }
    if (k1 < extent) {
      pv = chestnut_i64_add(pv, x1);
      store_scan_out(out_ptr, out_base + k1 * out_step, pv);
    }
    if (k2 < extent) {
      pv = chestnut_i64_add(pv, x2);
      store_scan_out(out_ptr, out_base + k2 * out_step, pv);
    }
    if (k3 < extent) {
      pv = chestnut_i64_add(pv, x3);
      store_scan_out(out_ptr, out_base + k3 * out_step, pv);
    }
    if (args.opcode == 1U && tid == (AMD_SCAN_BLOCK - 1U)) {
      long long* tt = (long long*)args.tile_totals;
      long long t_off = (long long)outer_idx * (long long)args.num_tiles + (long long)tile_idx;
      tt[t_off] = lds_v[cur][AMD_SCAN_BLOCK - 1U];
    }
#endif
    return;
  }

#if AMD_SCAN_IS_FLOAT
  if (args.opcode == 2U) {
    const float* pairs_in = (const float*)args.in0;
    float* pairs_out = (float*)args.out;
    const float sx0 = (k0 < extent) ? pairs_in[in_base + k0 * in_step] : 0.0f;
    const float cx0 = (k0 < extent) ? pairs_in[in_base + k0 * in_step + 1LL] : 0.0f;
    const float sx1 = (k1 < extent) ? pairs_in[in_base + k1 * in_step] : 0.0f;
    const float cx1 = (k1 < extent) ? pairs_in[in_base + k1 * in_step + 1LL] : 0.0f;
    const float sx2 = (k2 < extent) ? pairs_in[in_base + k2 * in_step] : 0.0f;
    const float cx2 = (k2 < extent) ? pairs_in[in_base + k2 * in_step + 1LL] : 0.0f;
    const float sx3 = (k3 < extent) ? pairs_in[in_base + k3 * in_step] : 0.0f;
    const float cx3 = (k3 < extent) ? pairs_in[in_base + k3 * in_step + 1LL] : 0.0f;
    float ts = 0.0f;
    float tc = 0.0f;
    if (k0 < extent) neumaier_combine(ts, tc, sx0, cx0);
    if (k1 < extent) neumaier_combine(ts, tc, sx1, cx1);
    if (k2 < extent) neumaier_combine(ts, tc, sx2, cx2);
    if (k3 < extent) neumaier_combine(ts, tc, sx3, cx3);
    lds_s[0][tid] = ts;
    lds_c[0][tid] = tc;
    chestnut_sync_wg();
    unsigned int cur = 0U;
    for (unsigned int offset = 1U; offset < AMD_SCAN_BLOCK; offset <<= 1) {
      unsigned int nxt = cur ^ 1U;
      float sv = lds_s[cur][tid];
      float cv = lds_c[cur][tid];
      if (tid >= offset) {
        float sl = lds_s[cur][tid - offset];
        float cl = lds_c[cur][tid - offset];
        neumaier_combine(sl, cl, sv, cv);
        sv = sl;
        cv = cl;
      }
      lds_s[nxt][tid] = sv;
      lds_c[nxt][tid] = cv;
      cur = nxt;
      chestnut_sync_wg();
    }
    float ps = (tid > 0U) ? lds_s[cur][tid - 1U] : 0.0f;
    float pc = (tid > 0U) ? lds_c[cur][tid - 1U] : 0.0f;
    if (k0 < extent) {
      neumaier_combine(ps, pc, sx0, cx0);
      long long p0 = out_base + k0 * out_step;
      pairs_out[p0] = ps;
      pairs_out[p0 + 1LL] = pc;
    }
    if (k1 < extent) {
      neumaier_combine(ps, pc, sx1, cx1);
      long long p1 = out_base + k1 * out_step;
      pairs_out[p1] = ps;
      pairs_out[p1 + 1LL] = pc;
    }
    if (k2 < extent) {
      neumaier_combine(ps, pc, sx2, cx2);
      long long p2 = out_base + k2 * out_step;
      pairs_out[p2] = ps;
      pairs_out[p2 + 1LL] = pc;
    }
    if (k3 < extent) {
      neumaier_combine(ps, pc, sx3, cx3);
      long long p3 = out_base + k3 * out_step;
      pairs_out[p3] = ps;
      pairs_out[p3 + 1LL] = pc;
    }
    if (args.tile_totals != 0ULL && tid == (AMD_SCAN_BLOCK - 1U)) {
      float* tt = (float*)args.tile_totals;
      long long t_off = ((long long)outer_idx * (long long)args.num_tiles +
                         (long long)tile_idx) * 2LL;
      tt[t_off] = lds_s[cur][AMD_SCAN_BLOCK - 1U];
      tt[t_off + 1LL] = lds_c[cur][AMD_SCAN_BLOCK - 1U];
    }
    return;
  }

  if (args.opcode == 3U) {
    if (tile_idx == 0U && args.in0 == args.out) return;
    float s_base = 0.0f;
    float c_base = 0.0f;
    if (tile_idx > 0U) {
      const float* tt = (const float*)args.tile_totals;
      long long t_off = ((long long)outer_idx * (long long)args.num_tiles +
                         (long long)(tile_idx - 1U)) * 2LL;
      s_base = tt[t_off];
      c_base = tt[t_off + 1LL];
    }
    const float* pairs_in = (const float*)args.in0;
    float* pairs_out = (float*)args.out;
#pragma unroll
    for (int j = 0; j < AMD_SCAN_ITEMS; ++j) {
      long long k = k0 + (long long)j;
      if (k < extent) {
        long long pin = in_base + k * in_step;
        long long pout = out_base + k * out_step;
        float sl = pairs_in[pin];
        float cl = pairs_in[pin + 1LL];
        float s = s_base;
        float c = c_base;
        neumaier_combine(s, c, sl, cl);
        pairs_out[pout] = s;
        pairs_out[pout + 1LL] = c;
      }
    }
    return;
  }
#endif

  if (args.opcode == 4U) {
#if AMD_SCAN_IS_FLOAT
    if (tile_idx == 0U && args.in0 == args.out && args.comp_va == 0ULL) return;
    float s_base = 0.0f;
    float c_base = 0.0f;
    if (tile_idx > 0U) {
      const float* tt = (const float*)args.tile_totals;
      long long t_off = ((long long)outer_idx * (long long)args.num_tiles +
                         (long long)(tile_idx - 1U)) * 2LL;
      s_base = tt[t_off];
      c_base = tt[t_off + 1LL];
    }
    const float* comp_in = (const float*)args.comp_va;
    const long long comp_row = (long long)outer_idx * extent;
#pragma unroll
    for (int j = 0; j < AMD_SCAN_ITEMS; ++j) {
      long long k = k0 + (long long)j;
      if (k < extent) {
        float sl = (float)in0[in_base + k * in_step];
        float s = s_base;
        float c = c_base;
        if (args.comp_va != 0ULL) {
          neumaier_combine(s, c, sl, comp_in[comp_row + k]);
        } else {
          chestnut_neumaier_add(s, c, sl);
        }
        float total = __builtin_isfinite(s) ? (s + c) : s;
        store_scan_out(out_ptr, out_base + k * out_step, total);
      }
    }
#else
    if (tile_idx == 0U && args.in0 == args.out) return;
    long long base = 0LL;
    if (tile_idx > 0U) {
      const long long* tt = (const long long*)args.tile_totals;
      long long t_off = (long long)outer_idx * (long long)args.num_tiles +
                        (long long)(tile_idx - 1U);
      base = tt[t_off];
    }
#pragma unroll
    for (int j = 0; j < AMD_SCAN_ITEMS; ++j) {
      long long k = k0 + (long long)j;
      if (k < extent) {
        long long vl = (long long)in0[in_base + k * in_step];
        store_scan_out(out_ptr, out_base + k * out_step, chestnut_i64_add(base, vl));
      }
    }
#endif
    return;
  }

  if (args.opcode == 5U || args.opcode == 6U) {
#if AMD_SCAN_IS_FLOAT
    const float x0 = (k0 < extent) ? (float)in0[in_base + k0 * in_step] : 1.0f;
    const float x1 = (k1 < extent) ? (float)in0[in_base + k1 * in_step] : 1.0f;
    const float x2 = (k2 < extent) ? (float)in0[in_base + k2 * in_step] : 1.0f;
    const float x3 = (k3 < extent) ? (float)in0[in_base + k3 * in_step] : 1.0f;
    float tp = 1.0f;
    if (k0 < extent) tp *= x0;
    if (k1 < extent) tp *= x1;
    if (k2 < extent) tp *= x2;
    if (k3 < extent) tp *= x3;
    lds_s[0][tid] = tp;
    chestnut_sync_wg();
    unsigned int cur = 0U;
    for (unsigned int offset = 1U; offset < AMD_SCAN_BLOCK; offset <<= 1) {
      unsigned int nxt = cur ^ 1U;
      float pv = lds_s[cur][tid];
      if (tid >= offset) {
        pv = lds_s[cur][tid - offset] * pv;
      }
      lds_s[nxt][tid] = pv;
      cur = nxt;
      chestnut_sync_wg();
    }
    float pp = (tid > 0U) ? lds_s[cur][tid - 1U] : 1.0f;
    if (k0 < extent) { pp *= x0; store_scan_out(out_ptr, out_base + k0 * out_step, pp); }
    if (k1 < extent) { pp *= x1; store_scan_out(out_ptr, out_base + k1 * out_step, pp); }
    if (k2 < extent) { pp *= x2; store_scan_out(out_ptr, out_base + k2 * out_step, pp); }
    if (k3 < extent) { pp *= x3; store_scan_out(out_ptr, out_base + k3 * out_step, pp); }
    if (args.opcode == 6U && tid == (AMD_SCAN_BLOCK - 1U)) {
      float* tt = (float*)args.tile_totals;
      long long t_off = (long long)outer_idx * (long long)args.num_tiles + (long long)tile_idx;
      tt[t_off] = lds_s[cur][AMD_SCAN_BLOCK - 1U];
    }
#else
    const long long x0 = (k0 < extent) ? (long long)in0[in_base + k0 * in_step] : 1LL;
    const long long x1 = (k1 < extent) ? (long long)in0[in_base + k1 * in_step] : 1LL;
    const long long x2 = (k2 < extent) ? (long long)in0[in_base + k2 * in_step] : 1LL;
    const long long x3 = (k3 < extent) ? (long long)in0[in_base + k3 * in_step] : 1LL;
    long long tp = 1LL;
    if (k0 < extent) tp = chestnut_i64_mul(tp, x0);
    if (k1 < extent) tp = chestnut_i64_mul(tp, x1);
    if (k2 < extent) tp = chestnut_i64_mul(tp, x2);
    if (k3 < extent) tp = chestnut_i64_mul(tp, x3);
    lds_v[0][tid] = tp;
    chestnut_sync_wg();
    unsigned int cur = 0U;
    for (unsigned int offset = 1U; offset < AMD_SCAN_BLOCK; offset <<= 1) {
      unsigned int nxt = cur ^ 1U;
      long long pv = lds_v[cur][tid];
      if (tid >= offset) {
        pv = chestnut_i64_mul(lds_v[cur][tid - offset], pv);
      }
      lds_v[nxt][tid] = pv;
      cur = nxt;
      chestnut_sync_wg();
    }
    long long pp = (tid > 0U) ? lds_v[cur][tid - 1U] : 1LL;
    if (k0 < extent) {
      pp = chestnut_i64_mul(pp, x0);
      store_scan_out(out_ptr, out_base + k0 * out_step, pp);
    }
    if (k1 < extent) {
      pp = chestnut_i64_mul(pp, x1);
      store_scan_out(out_ptr, out_base + k1 * out_step, pp);
    }
    if (k2 < extent) {
      pp = chestnut_i64_mul(pp, x2);
      store_scan_out(out_ptr, out_base + k2 * out_step, pp);
    }
    if (k3 < extent) {
      pp = chestnut_i64_mul(pp, x3);
      store_scan_out(out_ptr, out_base + k3 * out_step, pp);
    }
    if (args.opcode == 6U && tid == (AMD_SCAN_BLOCK - 1U)) {
      long long* tt = (long long*)args.tile_totals;
      long long t_off = (long long)outer_idx * (long long)args.num_tiles + (long long)tile_idx;
      tt[t_off] = lds_v[cur][AMD_SCAN_BLOCK - 1U];
    }
#endif
    return;
  }

  if (args.opcode == 7U) {
#if AMD_SCAN_IS_FLOAT
    if (tile_idx == 0U && args.in0 == args.out) return;
    float base = 1.0f;
    if (tile_idx > 0U) {
      const float* tt = (const float*)args.tile_totals;
      long long t_off = (long long)outer_idx * (long long)args.num_tiles +
                        (long long)(tile_idx - 1U);
      base = tt[t_off];
    }
#pragma unroll
    for (int j = 0; j < AMD_SCAN_ITEMS; ++j) {
      long long k = k0 + (long long)j;
      if (k < extent) {
        float vl = (float)in0[in_base + k * in_step];
        store_scan_out(out_ptr, out_base + k * out_step, base * vl);
      }
    }
#else
    if (tile_idx == 0U && args.in0 == args.out) return;
    long long base = 1LL;
    if (tile_idx > 0U) {
      const long long* tt = (const long long*)args.tile_totals;
      long long t_off = (long long)outer_idx * (long long)args.num_tiles +
                        (long long)(tile_idx - 1U);
      base = tt[t_off];
    }
#pragma unroll
    for (int j = 0; j < AMD_SCAN_ITEMS; ++j) {
      long long k = k0 + (long long)j;
      if (k < extent) {
        long long vl = (long long)in0[in_base + k * in_step];
        store_scan_out(out_ptr, out_base + k * out_step, chestnut_i64_mul(base, vl));
      }
    }
#endif
  }
}
"""

_COMPACT_SOURCE = r"""
#define AMD_SCAN_MAX_RANK 6
#define AMD_COMPACT_BLOCK 64

struct ChestnutCompactArgs {
  unsigned long long out;
  unsigned long long src;
  unsigned long long mask;
  unsigned long long prefix;
  unsigned long long max_rows;
  unsigned int n;
  unsigned int rank;
  unsigned int opcode;
  unsigned int reserved;
  unsigned int sizes[AMD_SCAN_MAX_RANK];
  long long src_strides[AMD_SCAN_MAX_RANK];
  long long mask_strides[AMD_SCAN_MAX_RANK];
};

typedef AMD_COMPACT_OUT_TYPE out_t;
typedef AMD_COMPACT_SRC_TYPE src_t;
typedef AMD_COMPACT_MASK_TYPE mask_t;

extern "C" __attribute__((
    global, amdgpu_flat_work_group_size(AMD_COMPACT_BLOCK, AMD_COMPACT_BLOCK)))
void compact_kernel(ChestnutCompactArgs args) {
  const unsigned int i = __builtin_amdgcn_workitem_id_x() +
                         __builtin_amdgcn_workgroup_id_x() * AMD_COMPACT_BLOCK;
  if (i >= args.n) return;

  unsigned int rem = i;
  long long src_offset = 0LL;
#if AMD_COMPACT_SAME_OUT_SRC
  long long mask_offset = 0LL;
#endif
#if AMD_COMPACT_OUT_INT64
  unsigned int coords[AMD_SCAN_MAX_RANK];
#endif
#pragma unroll
  for (int d = AMD_SCAN_MAX_RANK - 1; d >= 0; --d) {
    if (d < (int)args.rank) {
      unsigned int sz = args.sizes[d];
      unsigned int c = rem % sz;
      rem /= sz;
#if AMD_COMPACT_OUT_INT64
      coords[d] = c;
#endif
      src_offset += (long long)c * args.src_strides[d];
#if AMD_COMPACT_SAME_OUT_SRC
      mask_offset += (long long)c * args.mask_strides[d];
#endif
    } else {
#if AMD_COMPACT_OUT_INT64
      coords[d] = 0U;
#endif
    }
  }

  const long long* __restrict__ prefix = (const long long*)args.prefix;
#if AMD_COMPACT_SAME_OUT_SRC
  if (args.opcode == 0U) {
    const mask_t mval = ((const mask_t*)args.mask)[mask_offset];
#if AMD_COMPACT_MASK_IS_FLOAT
    const bool selected = ((float)mval != 0.0f);
#else
    const bool selected = ((long long)mval != 0LL);
#endif
    if (selected) {
      const long long row = prefix[i] - 1LL;
      if (row >= 0LL && (unsigned long long)row < args.max_rows) {
        out_t* __restrict__ out_ptr = (out_t*)args.out;
        const src_t* __restrict__ src_ptr = (const src_t*)args.src;
        out_ptr[row] = src_ptr[src_offset];
      }
    }
    return;
  }
#endif
#if AMD_COMPACT_OUT_INT64
  if (args.opcode == 1U) {
    const src_t sval = ((const src_t*)args.src)[src_offset];
#if AMD_COMPACT_SRC_IS_FLOAT
    const bool selected = ((float)sval != 0.0f);
#else
    const bool selected = ((long long)sval != 0LL);
#endif
    if (selected) {
      const long long row = prefix[i] - 1LL;
      if (row >= 0LL && (unsigned long long)row < args.max_rows) {
        long long* __restrict__ out_idx = (long long*)args.out;
        const long long base = row * (long long)args.rank;
#pragma unroll
        for (unsigned int d = 0U; d < AMD_SCAN_MAX_RANK; ++d) {
          if (d < args.rank) {
            out_idx[base + (long long)d] = (long long)coords[d];
          }
        }
      }
    }
  }
#endif
}
"""


def scan_signature(spec: AmdScanSpec) -> ScanSignature:
    return ScanSignature(spec.output.dtype, spec.source.dtype, scan_compute_dtype(spec))


def scan_kernel_source(signature: ScanSignature) -> str:
    expected_compute = (
        AmdElementwiseDType.FP32
        if (signature.output in _FLOATING or signature.source in _FLOATING)
        else AmdElementwiseDType.INT64
    )
    if signature.compute is not expected_compute:
        msg = (
            f"scan signature compute dtype must be {expected_compute} for "
            f"({signature.output}, {signature.source}), got {signature.compute}"
        )
        raise ValueError(msg)
    is_float = int(signature.compute is AmdElementwiseDType.FP32)
    out_bool = int(signature.output is AmdElementwiseDType.BOOL)
    out_uint8 = int(signature.output is AmdElementwiseDType.UINT8)
    out_int32 = int(signature.output is AmdElementwiseDType.INT32)
    out_int64 = int(signature.output is AmdElementwiseDType.INT64)
    return (
        f"#define AMD_SCAN_COMPUTE_TYPE {signature.compute.source_type}\n"
        f"#define AMD_SCAN_OUT_TYPE {signature.output.source_type}\n"
        f"#define AMD_SCAN_IN0_TYPE {signature.source.source_type}\n"
        f"#define AMD_SCAN_IS_FLOAT {is_float}\n"
        f"#define AMD_SCAN_OUT_BOOL {out_bool}\n"
        f"#define AMD_SCAN_OUT_UINT8 {out_uint8}\n"
        f"#define AMD_SCAN_OUT_INT32 {out_int32}\n"
        f"#define AMD_SCAN_OUT_INT64 {out_int64}\n" + _SCAN_SOURCE
    )


@functools.lru_cache(maxsize=128)
def _compile_scan_kernel(
    signature: ScanSignature, arch: str, _comgr_version: tuple[int, int]
) -> AmdKernelImage:
    return load_hsaco(compile_hip(scan_kernel_source(signature), arch=arch))


def scan_kernel(signature: ScanSignature, arch: str = "gfx1200") -> AmdKernelImage:
    return _compile_scan_kernel(signature, arch, comgr_version())


def scan_kernargs(kernel: AmdKernelImage, spec: AmdScanSpec) -> bytes:
    if kernel.kernarg_segment_size < AMD_SCAN_KERNARG_SIZE:
        msg = (
            f"scan kernel kernarg segment {kernel.kernarg_segment_size} is smaller "
            f"than {AMD_SCAN_KERNARG_SIZE}"
        )
        raise ValueError(msg)
    rank = len(spec.sizes)
    pad = AMD_SCAN_MAX_RANK - rank
    sizes = (*spec.sizes, *(1,) * pad)
    out_strides = (*spec.output.strides, *(0,) * pad)
    in_strides = (*spec.source.strides, *(0,) * pad)
    return struct.pack(
        _SCAN_KERNARG_FORMAT,
        spec.output.va,
        spec.source.va,
        spec.tile_totals_va,
        spec.comp_va,
        spec.scan_extent,
        spec.out_scan_stride,
        spec.in_scan_stride,
        spec.outer_elements,
        spec.num_tiles,
        rank,
        int(spec.operation),
        *sizes,
        *out_strides,
        *in_strides,
    ).ljust(kernel.kernarg_segment_size, b"\0")


def scan_launch(spec: AmdScanSpec) -> tuple[int, int]:
    return spec.workgroups * AMD_SCAN_LOCAL_THREADS, AMD_SCAN_LOCAL_THREADS


def compact_signature(spec: AmdCompactSpec) -> CompactSignature:
    mask_dt = AmdElementwiseDType.BOOL if spec.mask is None else spec.mask.dtype
    return CompactSignature(spec.out_dtype, spec.source.dtype, mask_dt)


def compact_kernel_source(signature: CompactSignature) -> str:
    if (
        signature.output is not signature.source
        and signature.output is not AmdElementwiseDType.INT64
    ):
        msg = (
            "compact signature output must match source (COMPACT_VALUES) or be INT64 "
            f"(NONZERO_INDICES), got {signature}"
        )
        raise ValueError(msg)
    same_out_src = int(signature.output is signature.source)
    out_int64 = int(signature.output is AmdElementwiseDType.INT64)
    src_is_float = int(signature.source in _FLOATING)
    mask_is_float = int(signature.mask in _FLOATING)
    return (
        f"#define AMD_COMPACT_OUT_TYPE {signature.output.source_type}\n"
        f"#define AMD_COMPACT_SRC_TYPE {signature.source.source_type}\n"
        f"#define AMD_COMPACT_MASK_TYPE {signature.mask.source_type}\n"
        f"#define AMD_COMPACT_SAME_OUT_SRC {same_out_src}\n"
        f"#define AMD_COMPACT_OUT_INT64 {out_int64}\n"
        f"#define AMD_COMPACT_SRC_IS_FLOAT {src_is_float}\n"
        f"#define AMD_COMPACT_MASK_IS_FLOAT {mask_is_float}\n" + _COMPACT_SOURCE
    )


@functools.lru_cache(maxsize=128)
def _compile_compact_kernel(
    signature: CompactSignature, arch: str, _comgr_version: tuple[int, int]
) -> AmdKernelImage:
    return load_hsaco(compile_hip(compact_kernel_source(signature), arch=arch))


def compact_kernel(signature: CompactSignature, arch: str = "gfx1200") -> AmdKernelImage:
    return _compile_compact_kernel(signature, arch, comgr_version())


def compact_kernargs(kernel: AmdKernelImage, spec: AmdCompactSpec) -> bytes:
    if kernel.kernarg_segment_size < AMD_COMPACT_KERNARG_SIZE:
        msg = (
            f"compact kernel kernarg segment {kernel.kernarg_segment_size} is smaller "
            f"than {AMD_COMPACT_KERNARG_SIZE}"
        )
        raise ValueError(msg)
    rank = len(spec.sizes)
    pad = AMD_SCAN_MAX_RANK - rank
    sizes = (*spec.sizes, *(1,) * pad)
    src_strides = (*spec.source.strides, *(0,) * pad)
    mask_strides = (
        (0,) * AMD_SCAN_MAX_RANK if spec.mask is None else (*spec.mask.strides, *(0,) * pad)
    )
    mask_va = 0 if spec.mask is None else spec.mask.va
    return struct.pack(
        _COMPACT_KERNARG_FORMAT,
        spec.out_va,
        spec.source.va,
        mask_va,
        spec.prefix_va,
        spec.effective_max_rows,
        spec.element_count,
        rank,
        int(spec.operation),
        0,
        *sizes,
        *src_strides,
        *mask_strides,
    ).ljust(kernel.kernarg_segment_size, b"\0")


def compact_launch(spec: AmdCompactSpec) -> tuple[int, int]:
    blocks = (spec.element_count + AMD_COMPACT_LOCAL_THREADS - 1) // AMD_COMPACT_LOCAL_THREADS
    return blocks * AMD_COMPACT_LOCAL_THREADS, AMD_COMPACT_LOCAL_THREADS


__all__ = [
    "AMD_COMPACT_KERNARG_SIZE",
    "AMD_COMPACT_LOCAL_THREADS",
    "AMD_SCAN_ITEMS_PER_THREAD",
    "AMD_SCAN_KERNARG_SIZE",
    "AMD_SCAN_LDS_BYTES",
    "AMD_SCAN_LOCAL_THREADS",
    "AMD_SCAN_MAX_RANK",
    "AMD_SCAN_TILE_ELEMENTS",
    "AmdCompactOperation",
    "AmdCompactSpec",
    "AmdScanOperation",
    "AmdScanSpec",
    "AmdScanWorkspace",
    "CompactSignature",
    "ScanSignature",
    "coalesce_scan_spec",
    "compact_kernargs",
    "compact_kernel",
    "compact_kernel_source",
    "compact_launch",
    "compact_signature",
    "plan_scan_dispatches",
    "plan_scan_workspace",
    "scan_compute_dtype",
    "scan_kernargs",
    "scan_kernel",
    "scan_kernel_source",
    "scan_launch",
    "scan_needs_work_buffer",
    "scan_signature",
    "validate_compact_spec",
    "validate_scan_spec",
]
