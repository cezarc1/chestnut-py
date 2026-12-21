"""Scan, compaction, ``im2col`` and scatter on the RTX 4090 (``nv_coverage_calls``), off the card.

The four families ``chestnut_py._coverage`` drives, each one launch a call, on the two
stand-ins ``test_nv_family_calls`` uses. On ``Card``, which records and runs nothing: each launch
is the AMD path's own bytes, grid and block (worked out here with the AMD modules' functions),
queued, not flushed; one kernel is built per AMD signature and a repeat builds none; a
zero-element call is refused or skipped as ``MemoryContext`` refuses or skips it, in the AMD
validators' words; FP16 and BF16 are refused by name with nothing sent; a span outside every live
allocation is refused; nothing is sent after a failed flush. Compiled by ``nvcc`` (or the disk
cache): each kernel has the AMD layout, block and shared memory.

On the recorded boot and the stand-in card (``CHESTNUT_NV_BOOT_TRACE``) a real ``NvContext`` is
underneath, and the stand-in runs ``tests/fakes/coverage_reference.py`` (the repository's
reference for these families) on the spec the launched bytes carry; the results are then compared
with CPU PyTorch (``torch.cumsum``, ``torch.nonzero``, ``F.unfold``, ``scatter_reduce`` ...). A
pass there proves the bytes, addresses, counts, geometry and call order reached the card as the
reference needs them; it says nothing about the card's own arithmetic, which only
``tests/e2e/test_nvidia_coverage_hardware.py`` checks, on the card.
"""

import dataclasses
import math
import struct
from typing import Any

import pytest
import torch

from chestnut_runtime import amd_im2col, amd_scan, amd_scatter
from chestnut_runtime.amd_generic import AmdGenericOperand
from chestnut_runtime.amd_im2col import (
    AmdConvLayoutSpec,
    AmdIm2ColAnySpec,
    AmdIm2ColOperation,
    AmdIm2ColSpec,
    AmdPool2dSpec,
)
from chestnut_runtime.amd_scan import (
    AmdCompactOperation,
    AmdCompactSpec,
    AmdScanOperation,
    AmdScanSpec,
)
from chestnut_runtime.amd_scatter import AmdScatterOperation, AmdScatterSpec
from chestnut_runtime.amd_vector import VIRTUAL_ADDRESS_BASE, AmdElementwiseDType
from chestnut_runtime.memory_context import AllocationNotFoundError, MemoryAccessBoundsError
from chestnut_runtime.nv_compute import NvLaunchError
from chestnut_runtime.nv_kernels import amd_kernel
from chestnut_runtime.nv_memory_context import NvMemoryContext, NvUnsupportedError
from chestnut_runtime.nv_unsupported import NvUnsupportedOperations
from tests.e2e.test_nvidia_coverage_hardware import im2col_expected, im2col_input_shape
from tests.fakes.coverage_reference import CoverageReference
from tests.unit.runtime.test_nv_amd_kernels import Family, _compiled, problems
from tests.unit.runtime.test_nv_family_calls import card, gpu, stand_in
from tests.unit.runtime.test_nv_kernels import BUILD_COMMAND, _image_built
from tests.unit.runtime.test_nv_memory_context import PAGE, Card

F, F16, BF16 = AmdElementwiseDType.FP32, AmdElementwiseDType.FP16, AmdElementwiseDType.BF16
I64, I32, U8, B = (
    AmdElementwiseDType.INT64,
    AmdElementwiseDType.INT32,
    AmdElementwiseDType.UINT8,
    AmdElementwiseDType.BOOL,
)
_PARAMETERS_AT = 0x160  # where nvcc's kernels find their parameters in constants buffer 0
_TORCH = {F: torch.float32, I64: torch.int64, I32: torch.int32, U8: torch.uint8, B: torch.bool}
__all__ = ["card", "gpu", "stand_in"]  # the fixtures, shared with test_nv_family_calls


def _segment(size: int) -> Any:  # noqa: ANN401 - stands in for AmdKernelImage
    return type("Segment", (), {"kernarg_segment_size": size})()


def _put(gpu: NvMemoryContext, values: torch.Tensor) -> int:
    va = gpu.allocate(max(values.numel() * values.element_size(), 1))
    gpu.write_va(va, values.contiguous().view(torch.uint8).numpy().tobytes())
    return va


def _get(gpu: NvMemoryContext, va: int, count: int, dtype: torch.dtype) -> torch.Tensor:
    size = torch.empty((), dtype=dtype).element_size()
    return torch.frombuffer(bytearray(gpu.read_va(va, count * size)), dtype=dtype).clone()


def _grid(count: int, seed: int) -> torch.Tensor:
    """Multiples of 1/4 in [-4, 4)."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-16, 16, (count,), generator=generator).float() / 4


@pytest.mark.parametrize(
    "name", ["run_amd_scan", "run_amd_compact", "run_amd_im2col", "run_amd_scatter"]
)
def test_the_four_families_are_no_longer_refusals(name: str) -> None:
    assert name not in vars(NvUnsupportedOperations)


# -- run_amd_scan ----------------------------------------------------------------------------
SCAN = Family("scan_kernel", amd_scan._SCAN_KERNARG_FORMAT, True, 256, amd_scan.AMD_SCAN_LDS_BYTES)
CUMSUM, CUMPROD = AmdScanOperation.CUMSUM, AmdScanOperation.CUMPROD
# (operation, output, source): cumsum and cumprod as _coverage.py asks for them, and the
# signatures its multi-pass plan adds (an INT64 spine for an integer sum).
SCAN_CASES = [
    (CUMSUM, F, F),
    (CUMSUM, I64, B),
    (CUMSUM, I64, I64),
    (CUMSUM, I64, I32),
    (CUMSUM, I64, U8),
    (CUMSUM, I32, I32),
    (CUMSUM, F, I64),
    (CUMPROD, F, F),
    (CUMPROD, I64, I64),
]


def _scan_spec(  # noqa: PLR0913, PLR0917 - one scan, as _coverage._scan builds it
    gpu: NvMemoryContext,
    operation: AmdScanOperation,
    output: AmdElementwiseDType,
    source: AmdElementwiseDType,
    outer: int,
    extent: int,
) -> AmdScanSpec:
    """Return a contiguous scan over the last dimension of ``outer`` rows of ``extent`` values."""
    out_va = gpu.allocate(outer * extent * output.element_size)
    in_va = gpu.allocate(outer * extent * source.element_size)
    return AmdScanSpec(
        operation,
        (outer,),
        AmdGenericOperand(out_va, output, (extent,)),
        AmdGenericOperand(in_va, source, (extent,)),
        extent,
        1,
        1,
    )


def _scan_plan(gpu: NvMemoryContext, spec: AmdScanSpec) -> tuple[AmdScanSpec, ...]:
    """Return the launches ``_coverage._scan`` makes for ``spec``, with its workspace allocated."""
    workspace = amd_scan.plan_scan_workspace(spec)
    scratch = gpu.allocate(workspace.total_bytes + 16) if workspace.total_bytes else 0
    return amd_scan.plan_scan_dispatches(spec, scratch)


def _scan_launch(spec: AmdScanSpec) -> tuple[Any, bytes, tuple[int, ...], tuple[int, ...]]:
    """Return the kernel, bytes, grid and block the AMD path launches for one planned ``spec``."""
    launched = spec
    if spec.operation in (CUMSUM, CUMPROD):
        launched = amd_scan.coalesce_scan_spec(spec)
    signature = amd_scan.scan_signature(launched)
    kernel = amd_kernel("scan_kernel", amd_scan.scan_kernel_source(signature))
    args = amd_scan.scan_kernargs(_segment(amd_scan.AMD_SCAN_KERNARG_SIZE), launched)
    threads, local = amd_scan.scan_launch(launched)
    return kernel, args, (threads // local, 1, 1), (local, 1, 1)


@pytest.mark.parametrize(
    ("operation", "output", "source"),
    SCAN_CASES,
    ids=[f"{o.name} {a.name}<-{b.name}" for o, a, b in SCAN_CASES],
)
def test_run_amd_scan_queues_the_amd_bytes_grid_and_block(
    card: Card,
    gpu: NvMemoryContext,
    operation: AmdScanOperation,
    output: AmdElementwiseDType,
    source: AmdElementwiseDType,
) -> None:
    spec = _scan_spec(gpu, operation, output, source, 3, 700)
    card.sent.clear()
    gpu.run_amd_scan(spec)
    kernel, args, grid, block = _scan_launch(spec)
    assert card.sent == [("bound", "scan_kernel"), ("enqueue", kernel, args, grid, block)]
    assert len(args) == amd_scan.AMD_SCAN_KERNARG_SIZE == 192
    assert (grid, block) == ((3, 1, 1), (256, 1, 1))  # a block a row: 700 is one tile
    assert card.queued == 1


@pytest.mark.parametrize(
    "extent",
    [1, 1024, 1025, 1024 * 1024, 1024 * 1024 + 1],
    ids=["1", "1,024 (one tile)", "1,025", "1,048,576 (one spine level)", "1,048,577 (two)"],
)
@pytest.mark.parametrize("operation", [CUMSUM, CUMPROD], ids=["cumsum", "cumprod"])
def test_each_launch_of_the_multi_pass_plan_is_the_amd_paths_on_each_side_of_its_boundaries(
    card: Card, gpu: NvMemoryContext, operation: AmdScanOperation, extent: int
) -> None:
    # _coverage._scan's plan: one launch up to a tile of 1,024; then a partial scan, the spine
    # (one more level past 1,024 tiles) and a propagation, each one launch, in order.
    spec = _scan_spec(gpu, operation, F, F, 1, extent)
    plan = _scan_plan(gpu, spec)
    card.sent.clear()
    for step in plan:
        gpu.run_amd_scan(step)
    enqueued = [s[1:] for s in card.sent if s[0] == "enqueue"]
    assert enqueued == [_scan_launch(step) for step in plan]
    expected = {1: 1, 1024: 1, 1025: 3, 1024 * 1024: 3, 1024 * 1024 + 1: 5}[extent]
    assert len(plan) == card.queued == expected


def test_one_scan_kernel_is_built_per_signature(card: Card, gpu: NvMemoryContext) -> None:
    for output, source in ((F, F), (F, F), (I64, B), (F, F), (I64, B)):
        gpu.run_amd_scan(_scan_spec(gpu, CUMSUM, output, source, 2, 5))
    gpu.run_amd_scan(_scan_spec(gpu, CUMPROD, F, F, 2, 5))  # the opcode is in the bytes
    assert [s for s in card.sent if s[0] == "bound"] == [("bound", "scan_kernel")] * 2


def test_a_zero_element_scan_is_refused_as_the_amd_path_refuses_it_with_nothing_sent(
    card: Card, gpu: NvMemoryContext
) -> None:
    va = gpu.allocate(PAGE)
    operand = AmdGenericOperand(va, F, (4,))
    before = len(card.sent)
    for spec in (
        AmdScanSpec(CUMSUM, (0,), operand, operand, 4, 1, 1),
        AmdScanSpec(CUMSUM, (1,), operand, operand, 0, 1, 1),
    ):
        with pytest.raises(ValueError, match=r".") as amd:
            amd_scan.validate_scan_spec(spec)
        with pytest.raises(ValueError, match=r".") as nv:
            gpu.run_amd_scan(spec)
        assert str(nv.value) == str(amd.value)
    assert card.sent[before:] == []


@pytest.mark.parametrize(
    ("output", "source"), [(F16, F16), (F, BF16), (BF16, F)], ids=["FP16", "BF16 in", "BF16 out"]
)
def test_16_bit_float_scans_are_refused_by_name_with_nothing_sent(
    card: Card, gpu: NvMemoryContext, output: AmdElementwiseDType, source: AmdElementwiseDType
) -> None:
    spec = _scan_spec(gpu, CUMSUM, output, source, 2, 5)
    before = len(card.sent)
    with pytest.raises(NvUnsupportedError) as raised:
        gpu.run_amd_scan(spec)
    half = output if output is not F else source
    for name in ("run_amd_scan", "CUMSUM", half.value, "NVIDIA cards"):
        assert name in str(raised.value)
    assert card.sent[before:] == []


def test_a_scan_naming_memory_outside_every_live_allocation_is_refused(
    card: Card, gpu: NvMemoryContext
) -> None:
    spec = _scan_spec(gpu, CUMSUM, F, F, 2, 5)
    three_rows = AmdScanSpec(CUMSUM, (3,), spec.output, spec.source, 5, 1, 1)  # 15 of 10 values
    before = len(card.sent)
    with pytest.raises(MemoryAccessBoundsError):
        gpu.run_amd_scan(three_rows)
    gpu.free(spec.source.va)
    with pytest.raises(AllocationNotFoundError):
        gpu.run_amd_scan(spec)
    assert card.sent[before:] == []


@pytest.mark.skipif(not _image_built(), reason=f"build the compiler image: {BUILD_COMMAND}")
@pytest.mark.parametrize(
    ("output", "source"),
    sorted({(o, s) for _op, o, s in SCAN_CASES}),
    ids=lambda pair: pair.name,
)
def test_each_scan_kernel_compiles_with_amds_layout_block_and_shared_memory(
    output: AmdElementwiseDType, source: AmdElementwiseDType
) -> None:
    signature = amd_scan.scan_signature(_scan_spec_shape(CUMSUM, output, source))
    kernel = amd_kernel("scan_kernel", amd_scan.scan_kernel_source(signature))
    assert problems(SCAN, kernel) == []


def _scan_spec_shape(
    operation: AmdScanOperation, output: AmdElementwiseDType, source: AmdElementwiseDType
) -> AmdScanSpec:
    """Return a spec for its signature alone (no memory)."""
    return AmdScanSpec(
        operation, (), AmdGenericOperand(0, output, ()), AmdGenericOperand(0, source, ()), 1, 1, 1
    )


# -- on the stand-in card, a real NvContext underneath -----------------------------------------
class Launches:
    """The specs a test launches, in order, for the stand-in's emulator.

    The stand-in knows a kernel by its first 256 bytes of code, which kernels of one family but
    different dtypes may share; so it is not asked which kernel ran. Each launch must instead be
    the next spec's AMD bytes (in constants buffer 0, where nvcc's kernels read them) and the AMD
    path's thread count; the reference then runs on that spec.
    """

    def __init__(self, pack: Any, launch: Any, run: Any) -> None:  # noqa: ANN401
        self.specs: list[Any] = []
        self.ran: list[Any] = []
        self._pack, self._launch, self._run = pack, launch, run

    def emulate(self, model: Any, constants: bytes, grid: list[int], block: list[int]) -> None:  # noqa: ANN401
        assert self.specs, "a launch the test did not make"
        spec = self.specs.pop(0)
        packed = self._pack(spec)
        assert constants[_PARAMETERS_AT : _PARAMETERS_AT + len(packed)] == packed, spec
        threads, local = self._launch(spec)
        assert (grid[0] * block[0], block[0]) == (threads, local), spec
        self._run(CoverageReference(model.va_read, model.va_write), spec)
        self.ran.append(spec)


def _scan_launches(model: Any, signatures: set[amd_scan.ScanSignature]) -> Launches:  # noqa: ANN401
    launches = Launches(
        lambda spec: amd_scan.scan_kernargs(_segment(amd_scan.AMD_SCAN_KERNARG_SIZE), spec),
        amd_scan.scan_launch,
        CoverageReference.run_scan,
    )
    for signature in signatures:
        kernel = amd_kernel("scan_kernel", amd_scan.scan_kernel_source(signature))
        model.register("scan_kernel", _compiled(kernel), launches.emulate)
    return launches


def _scan_values(dtype: AmdElementwiseDType, operation: AmdScanOperation, count: int) -> Any:  # noqa: ANN401
    """Values whose sums and products are exact in the reference and in CPU PyTorch."""
    generator = torch.Generator().manual_seed(count)
    if dtype is B:
        return torch.randint(0, 2, (count,), generator=generator).bool()
    if operation is CUMPROD:
        # Mostly +-1 with a few 2 and 0.5 (2 for integers): products stay powers of two.
        picks = torch.randint(0, 50, (count,), generator=generator)
        values = torch.where(picks < 24, 1.0, -1.0)
        values = torch.where(picks == 48, 2.0, values)
        values = torch.where(picks == 49, 0.5 if dtype is F else 2.0, values)
        return values.to(_TORCH[dtype])
    if dtype is F:
        return _grid(count, count)
    return torch.randint(-100, 100, (count,), generator=generator).to(_TORCH[dtype])


STAND_IN_SCANS = [(CUMSUM, F, F), (CUMSUM, I64, B), (CUMSUM, I64, I32), (CUMPROD, F, F),
                  (CUMPROD, I64, I64)]  # fmt: skip


@pytest.mark.parametrize(
    ("operation", "output", "source"),
    STAND_IN_SCANS,
    ids=[f"{o.name} {a.name}<-{b.name}" for o, a, b in STAND_IN_SCANS],
)
def test_on_the_stand_in_a_scan_planned_as_coverage_plans_it_gives_cpu_pytorchs_answer(
    stand_in: tuple[NvMemoryContext, Any],
    operation: AmdScanOperation,
    output: AmdElementwiseDType,
    source: AmdElementwiseDType,
) -> None:
    # Two rows each of 1 and 1,024 values (one launch), and of 1,025 and 2,500 (a partial scan,
    # one spine launch and a propagation), each launch's bytes the next planned spec's.
    gpu, model = stand_in
    plans = {}
    for extent in (1, 1024, 1025, 2500):
        values = _scan_values(source, operation, 2 * extent).view(2, extent)
        spec = _scan_spec(gpu, operation, output, source, 2, extent)
        gpu.write_va(spec.source.va, values.contiguous().view(torch.uint8).numpy().tobytes())
        plans[extent] = (values, spec, _scan_plan(gpu, spec))
    signatures = {amd_scan.scan_signature(step) for _v, _s, plan in plans.values() for step in plan}
    launches = _scan_launches(model, signatures)
    for extent, (values, spec, plan) in plans.items():
        for step in plan:
            launched = step
            if step.operation in (CUMSUM, CUMPROD):
                launched = amd_scan.coalesce_scan_spec(step)
            launches.specs.append(launched)
            gpu.run_amd_scan(step)
        got = _get(gpu, spec.output.va, 2 * extent, _TORCH[output]).view(2, extent)
        scan = torch.cumsum if operation is CUMSUM else torch.cumprod
        want = scan(values, 1, dtype=_TORCH[output])
        assert torch.equal(got, want), extent
        assert len(plan) == (1 if extent <= 1024 else 3)
    assert launches.specs == []
    gpu.close()


# -- run_amd_compact -------------------------------------------------------------------------
COMPACT = Family("compact_kernel", amd_scan._COMPACT_KERNARG_FORMAT, True, 64, 0)
NONZERO, VALUES = AmdCompactOperation.NONZERO_INDICES, AmdCompactOperation.COMPACT_VALUES
# (operation, source, mask): nonzero of each dtype, masked_select of each with a BOOL mask (the
# only mask _coverage.py gives), and a non-BOOL mask the AMD signature also takes.
COMPACT_CASES = [
    (NONZERO, F, None), (NONZERO, I64, None), (NONZERO, I32, None), (NONZERO, U8, None),
    (NONZERO, B, None), (VALUES, F, B), (VALUES, I64, B), (VALUES, I32, B), (VALUES, U8, B),
    (VALUES, B, B), (VALUES, F, F),
]  # fmt: skip
COMPACT_IDS = [
    f"{o.name} {s.name} {'' if m is None else m.name}".strip() for o, s, m in COMPACT_CASES
]


def _compact_spec(  # noqa: PLR0913, PLR0917 - one compaction, as _coverage.py builds it
    gpu: NvMemoryContext,
    operation: AmdCompactOperation,
    source: AmdElementwiseDType,
    mask: AmdElementwiseDType | None,
    sizes: tuple[int, ...],
    max_rows: int | None = None,
) -> AmdCompactSpec:
    """Return a compaction of contiguous ``sizes``, its operands and output allocated."""
    count = math.prod(sizes)
    strides = tuple(math.prod(sizes[d + 1 :]) for d in range(len(sizes)))
    rows = count if max_rows is None else max_rows
    out_dtype = I64 if operation is NONZERO else source
    width = len(sizes) if operation is NONZERO else 1
    out_va = gpu.allocate(max(rows * width * out_dtype.element_size, 1))
    mask_operand = None
    if mask is not None:
        mask_operand = AmdGenericOperand(gpu.allocate(count * mask.element_size), mask, strides)
    return AmdCompactSpec(
        operation,
        sizes,
        out_va,
        out_dtype,
        AmdGenericOperand(gpu.allocate(count * source.element_size), source, strides),
        gpu.allocate(count * 8),
        mask_operand,
        max_rows,
    )


def _compact_launch(spec: AmdCompactSpec) -> tuple[Any, bytes, tuple[int, ...], tuple[int, ...]]:
    """Return the kernel, bytes, grid and block the AMD path launches for ``spec``."""
    signature = amd_scan.compact_signature(spec)
    kernel = amd_kernel("compact_kernel", amd_scan.compact_kernel_source(signature))
    args = amd_scan.compact_kernargs(_segment(amd_scan.AMD_COMPACT_KERNARG_SIZE), spec)
    threads, local = amd_scan.compact_launch(spec)
    return kernel, args, (threads // local, 1, 1), (local, 1, 1)


@pytest.mark.parametrize(
    ("operation", "source", "mask"),
    COMPACT_CASES,
    ids=COMPACT_IDS,
)
def test_run_amd_compact_queues_the_amd_bytes_grid_and_block(
    card: Card,
    gpu: NvMemoryContext,
    operation: AmdCompactOperation,
    source: AmdElementwiseDType,
    mask: AmdElementwiseDType | None,
) -> None:
    spec = _compact_spec(gpu, operation, source, mask, (3, 5, 7), max_rows=40)
    card.sent.clear()
    gpu.run_amd_compact(spec)
    kernel, args, grid, block = _compact_launch(spec)
    assert card.sent == [("bound", "compact_kernel"), ("enqueue", kernel, args, grid, block)]
    assert len(args) == amd_scan.AMD_COMPACT_KERNARG_SIZE == 176
    assert (grid, block) == ((2, 1, 1), (64, 1, 1))  # 105 elements: two blocks of 64
    assert card.queued == 1


def test_one_compact_kernel_is_built_per_signature(card: Card, gpu: NvMemoryContext) -> None:
    for operation, source, mask in [(NONZERO, B, None), (NONZERO, B, None), (VALUES, F, B)] * 2:
        gpu.run_amd_compact(_compact_spec(gpu, operation, source, mask, (9,)))
    assert [s for s in card.sent if s[0] == "bound"] == [("bound", "compact_kernel")] * 2


def test_a_zero_element_compaction_is_refused_as_the_amd_path_refuses_it_with_nothing_sent(
    card: Card, gpu: NvMemoryContext
) -> None:
    va = gpu.allocate(PAGE)
    source = AmdGenericOperand(va, B, (1,))
    spec = AmdCompactSpec(NONZERO, (0,), va + 64, I64, source, va + 128)
    before = len(card.sent)
    with pytest.raises(ValueError, match=r".") as amd:
        amd_scan.validate_compact_spec(spec)
    with pytest.raises(ValueError, match=r".") as nv:
        gpu.run_amd_compact(spec)
    assert str(nv.value) == str(amd.value)
    assert card.sent[before:] == []


def test_a_compaction_with_no_rows_to_write_is_launched_as_the_amd_path_launches_it(
    card: Card, gpu: NvMemoryContext
) -> None:
    # _coverage.py reads the count first and makes no call for zero rows; MemoryContext launches
    # one anyway (max_rows 0: every thread finds its row past the end and writes nothing).
    spec = _compact_spec(gpu, NONZERO, B, None, (70,), max_rows=0)
    card.sent.clear()
    gpu.run_amd_compact(spec)
    assert [s[1:] for s in card.sent if s[0] == "enqueue"] == [_compact_launch(spec)]


@pytest.mark.parametrize(
    ("operation", "source", "mask"),
    [(NONZERO, F16, None), (NONZERO, BF16, None), (VALUES, F16, B), (VALUES, F, BF16)],
    ids=["nonzero FP16", "nonzero BF16", "values FP16", "BF16 mask"],
)
def test_16_bit_float_compactions_are_refused_by_name_with_nothing_sent(
    card: Card,
    gpu: NvMemoryContext,
    operation: AmdCompactOperation,
    source: AmdElementwiseDType,
    mask: AmdElementwiseDType | None,
) -> None:
    spec = _compact_spec(gpu, operation, source, mask, (9,))
    before = len(card.sent)
    with pytest.raises(NvUnsupportedError) as raised:
        gpu.run_amd_compact(spec)
    half = source if source in (F16, BF16) else mask
    assert half is not None
    for name in ("run_amd_compact", operation.name, half.value, "NVIDIA cards"):
        assert name in str(raised.value)
    assert card.sent[before:] == []


def test_a_compaction_naming_memory_outside_every_live_allocation_is_refused(
    card: Card, gpu: NvMemoryContext
) -> None:
    spec = _compact_spec(gpu, NONZERO, B, None, (9,))
    longer = AmdCompactSpec(NONZERO, (10,), spec.out_va, I64, spec.source, spec.prefix_va)
    before = len(card.sent)
    with pytest.raises(MemoryAccessBoundsError):
        gpu.run_amd_compact(longer)
    gpu.free(spec.prefix_va)
    with pytest.raises(AllocationNotFoundError):
        gpu.run_amd_compact(spec)
    assert card.sent[before:] == []


@pytest.mark.skipif(not _image_built(), reason=f"build the compiler image: {BUILD_COMMAND}")
@pytest.mark.parametrize(
    ("operation", "source", "mask"),
    COMPACT_CASES,
    ids=COMPACT_IDS,
)
def test_each_compact_kernel_compiles_with_amds_layout_and_block(
    operation: AmdCompactOperation, source: AmdElementwiseDType, mask: AmdElementwiseDType | None
) -> None:
    out = I64 if operation is NONZERO else source
    signature = amd_scan.CompactSignature(out, source, B if mask is None else mask)
    kernel = amd_kernel("compact_kernel", amd_scan.compact_kernel_source(signature))
    assert problems(COMPACT, kernel) == []


def _cumsum_on(gpu: NvMemoryContext, scans: Launches, flags: torch.Tensor) -> tuple[int, int]:
    """Run ``_coverage``'s int64 cumsum of ``flags`` (BOOL); return the prefix and its last value.

    The count is read back as ``_coverage.nonzero`` reads it: the read flushes the queued scan.
    """
    count = flags.numel()
    spec = _scan_spec(gpu, CUMSUM, I64, B, 1, count)
    gpu.write_va(spec.source.va, flags.contiguous().view(torch.uint8).numpy().tobytes())
    for step in _scan_plan(gpu, spec):
        coalesced = step.operation is CUMSUM
        scans.specs.append(amd_scan.coalesce_scan_spec(step) if coalesced else step)
        gpu.run_amd_scan(step)
    (total,) = struct.unpack("<q", gpu.read_va(spec.output.va + (count - 1) * 8, 8))
    return spec.output.va, total


def _masks(sizes: tuple[int, ...]) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(math.prod(sizes))
    return {
        "all false": torch.zeros(sizes, dtype=torch.bool),
        "all true": torch.ones(sizes, dtype=torch.bool),
        "random": torch.randint(0, 2, sizes, generator=generator).bool(),
        "last only": torch.arange(math.prod(sizes)).view(sizes) == math.prod(sizes) - 1,
    }


@pytest.mark.parametrize("sizes", [(1500,), (3, 5, 7)], ids=["1,500", "3x5x7"])
def test_on_the_stand_in_nonzero_and_masked_select_as_coverage_runs_them_give_cpu_pytorchs(
    stand_in: tuple[NvMemoryContext, Any], sizes: tuple[int, ...]
) -> None:
    # _coverage.nonzero and masked_select: an int64 cumsum of the flags (a multi-pass plan at
    # 1,500), the count read back (a flush), then one compaction if it is not zero; masks all
    # false, all true, random and only the last element set.
    gpu, model = stand_in
    compactions = Launches(
        lambda spec: amd_scan.compact_kernargs(_segment(amd_scan.AMD_COMPACT_KERNARG_SIZE), spec),
        amd_scan.compact_launch,
        CoverageReference.run_compact,
    )
    for signature in (amd_scan.CompactSignature(I64, B, B), amd_scan.CompactSignature(F, F, B)):
        kernel = amd_kernel("compact_kernel", amd_scan.compact_kernel_source(signature))
        model.register("compact_kernel", _compiled(kernel), compactions.emulate)
    scans = _scan_launches(
        model, {amd_scan.ScanSignature(I64, B, I64), amd_scan.ScanSignature(I64, I64, I64)}
    )
    values = _grid(math.prod(sizes), 5).view(sizes)
    values_va = _put(gpu, values)
    strides = tuple(values.stride())
    for name, mask in _masks(sizes).items():
        prefix, count = _cumsum_on(gpu, scans, mask.flatten())
        assert count == int(mask.sum()), name
        if count == 0:
            continue
        rank = len(sizes)
        nonzero = AmdCompactSpec(
            NONZERO, sizes, gpu.allocate(count * rank * 8), I64,
            AmdGenericOperand(_put(gpu, mask), B, strides), prefix, max_rows=count,
        )  # fmt: skip
        selected = AmdCompactSpec(
            VALUES, sizes, gpu.allocate(count * 4), F, AmdGenericOperand(values_va, F, strides),
            prefix, AmdGenericOperand(_put(gpu, mask), B, strides), max_rows=count,
        )  # fmt: skip
        compactions.specs += [nonzero, selected]
        gpu.run_amd_compact(nonzero)
        gpu.run_amd_compact(selected)
        got = _get(gpu, nonzero.out_va, count * rank, torch.int64).view(count, rank)
        assert torch.equal(got, torch.nonzero(mask)), name
        assert torch.equal(_get(gpu, selected.out_va, count, torch.float32), values[mask]), name
    assert compactions.specs == []
    assert len(compactions.ran) == 6  # all false makes no call
    gpu.close()


# -- run_amd_im2col --------------------------------------------------------------------------
Im2Col = AmdIm2ColOperation
_DUMMY = VIRTUAL_ADDRESS_BASE + (1 << 32)  # an address the AMD validators take; never reached


def _im2col_family(operation: AmdIm2ColOperation) -> Family:
    return Family(f"{operation.value}_kernel", amd_im2col._KERNARG_FORMAT, True, 256, 0)


# One spec of each operation, at shapes with every field the spec has away from its default:
# stride, padding, dilation (unfold and fold: the only specs that have it), groups, a strided
# (channels-last) input, a bias with a stride, count_include_pad off and a divisor override.
_CHANNELS_LAST = (7 * 6 * 4, 1, 6 * 4, 4)  # (2, 4, 7, 6) stored as (2, 7, 6, 4)
IM2COL_SPECS: dict[str, AmdIm2ColAnySpec] = {
    "im2col": AmdIm2ColSpec(
        Im2Col.IM2COL, F, _DUMMY, _DUMMY + 2**20, 2, 4, 7, 6, 3, 2, groups=2, stride_h=2,
        pad_h=1, pad_w=1, dilation_h=2,
    ),
    "im2col channels-last": AmdIm2ColSpec(
        Im2Col.IM2COL, F, _DUMMY, _DUMMY + 2**20, 2, 4, 7, 6, 2, 3, stride_w=2, pad_w=1,
        dilation_w=2, in_strides=_CHANNELS_LAST,
    ),
    "col2im": AmdIm2ColSpec(
        Im2Col.COL2IM, F, _DUMMY, _DUMMY + 2**20, 2, 4, 7, 6, 3, 2, groups=2, stride_h=2,
        pad_h=1, pad_w=1, dilation_h=2,
    ),
    "gcnl_to_nchw bias": AmdConvLayoutSpec(
        Im2Col.GCNL_TO_NCHW, F, _DUMMY, _DUMMY + 2**20, 2, 6, 4, 5, groups=2,
        bias_va=_DUMMY + 2**21, bias_stride=2,
    ),
    "gcnl_to_nchw": AmdConvLayoutSpec(Im2Col.GCNL_TO_NCHW, F, _DUMMY, _DUMMY + 2**20, 2, 6, 4, 5),
    "nchw_to_gcnl channels-last": AmdConvLayoutSpec(
        Im2Col.NCHW_TO_GCNL, F, _DUMMY, _DUMMY + 2**20, 2, 4, 7, 6, groups=2,
        in_strides=_CHANNELS_LAST,
    ),
    "avg_pool2d_forward": AmdPool2dSpec(
        Im2Col.AVG_POOL2D_FORWARD, F, _DUMMY, _DUMMY + 2**20, 2, 3, 7, 6, 4, 4, 3, 2, 2, 2, 1,
        1, count_include_pad=False,
    ),
    "avg_pool2d_backward": AmdPool2dSpec(
        Im2Col.AVG_POOL2D_BACKWARD, F, _DUMMY, _DUMMY + 2**20, 2, 3, 7, 6, 4, 4, 3, 2, 2, 2, 1,
        1, divisor_override=3,
    ),
    "adaptive_avg_pool2d_forward": AmdPool2dSpec(
        Im2Col.ADAPTIVE_AVG_POOL2D_FORWARD, F, _DUMMY, _DUMMY + 2**20, 2, 3, 7, 6, 3, 4
    ),
    "adaptive_avg_pool2d_backward": AmdPool2dSpec(
        Im2Col.ADAPTIVE_AVG_POOL2D_BACKWARD, F, _DUMMY, _DUMMY + 2**20, 2, 3, 7, 6, 3, 4
    ),
}  # fmt: skip


def _on(gpu: NvMemoryContext, spec: AmdIm2ColAnySpec) -> AmdIm2ColAnySpec:
    """Return ``spec`` on memory allocated for each span the AMD validator gives it."""
    out, source, *bias = amd_im2col.validate_im2col_spec(spec)
    moved: dict[str, int] = {"out_va": gpu.allocate(out.size), "in_va": gpu.allocate(source.size)}
    if bias:
        moved["bias_va"] = gpu.allocate(bias[0].size)
    return dataclasses.replace(spec, **moved)


def _im2col_launch(spec: AmdIm2ColAnySpec) -> tuple[Any, bytes, tuple[int, ...], tuple[int, ...]]:
    """Return the kernel, bytes, grid and block the AMD path launches for ``spec``."""
    signature = amd_im2col.im2col_signature(spec)
    entry = f"{spec.operation.value}_kernel"
    kernel = amd_kernel(entry, amd_im2col.im2col_kernel_source(signature))
    args = amd_im2col.im2col_kernargs(_segment(amd_im2col.AMD_IM2COL_KERNARG_SIZE), spec)
    threads, local = amd_im2col.im2col_launch(spec)
    return kernel, args, (threads // local, 1, 1), (local, 1, 1)


@pytest.mark.parametrize("name", sorted(IM2COL_SPECS))
def test_run_amd_im2col_queues_the_amd_bytes_grid_and_block(
    card: Card, gpu: NvMemoryContext, name: str
) -> None:
    spec = _on(gpu, IM2COL_SPECS[name])
    card.sent.clear()
    gpu.run_amd_im2col(spec)
    kernel, args, grid, block = _im2col_launch(spec)
    assert card.sent == [("bound", kernel.name), ("enqueue", kernel, args, grid, block)]
    assert len(args) == amd_im2col.AMD_IM2COL_KERNARG_SIZE == 152
    assert grid[0] * 256 >= spec.output_elements > (grid[0] - 1) * 256
    assert card.queued == 1


def test_one_im2col_kernel_is_built_per_operation_and_dtype(
    card: Card, gpu: NvMemoryContext
) -> None:
    for name in ("im2col", "im2col channels-last", "col2im", "gcnl_to_nchw", "gcnl_to_nchw bias"):
        gpu.run_amd_im2col(_on(gpu, IM2COL_SPECS[name]))
    built = [s[1] for s in card.sent if s[0] == "bound"]
    assert built == ["im2col_kernel", "col2im_kernel", "gcnl_to_nchw_kernel"]


@pytest.mark.parametrize(
    "spec",
    [
        AmdIm2ColSpec(Im2Col.IM2COL, F, _DUMMY, _DUMMY + 2**20, 0, 4, 7, 6, 3, 2),
        AmdConvLayoutSpec(Im2Col.GCNL_TO_NCHW, F, _DUMMY, _DUMMY + 2**20, 2, 0, 4, 5),
        AmdPool2dSpec(
            Im2Col.ADAPTIVE_AVG_POOL2D_FORWARD, F, _DUMMY, _DUMMY + 2**20, 2, 3, 0, 6, 3, 4
        ),
    ],
    ids=["no batch", "no channels", "no rows"],
)
def test_a_zero_element_im2col_is_refused_as_the_amd_path_refuses_it_with_nothing_sent(
    card: Card, gpu: NvMemoryContext, spec: AmdIm2ColAnySpec
) -> None:
    gpu.allocate(PAGE)
    before = len(card.sent)
    with pytest.raises(ValueError, match=r".") as amd:
        amd_im2col.validate_im2col_spec(spec)
    with pytest.raises(ValueError, match=r".") as nv:
        gpu.run_amd_im2col(spec)
    assert str(nv.value) == str(amd.value)
    assert card.sent[before:] == []


@pytest.mark.parametrize(
    ("name", "changes", "half"),
    [
        ("im2col", {"dtype": F16}, F16),
        ("avg_pool2d_forward", {"dtype": BF16}, BF16),
        ("gcnl_to_nchw", {"dtype": BF16, "in_dtype": F}, BF16),  # FP32 in, BF16 out
    ],
    ids=["im2col FP16", "avg pool BF16", "gcnl_to_nchw BF16 out"],
)
def test_16_bit_float_im2col_is_refused_by_name_with_nothing_sent(
    card: Card, gpu: NvMemoryContext, name: str, changes: dict[str, Any], half: AmdElementwiseDType
) -> None:
    spec = _on(gpu, dataclasses.replace(IM2COL_SPECS[name], **changes))
    before = len(card.sent)
    with pytest.raises(NvUnsupportedError) as raised:
        gpu.run_amd_im2col(spec)
    for word in ("run_amd_im2col", spec.operation.name, half.value, "NVIDIA cards"):
        assert word in str(raised.value)
    assert card.sent[before:] == []


def test_an_im2col_naming_memory_outside_every_live_allocation_is_refused(
    card: Card, gpu: NvMemoryContext
) -> None:
    spec = _on(gpu, IM2COL_SPECS["im2col"])
    assert isinstance(spec, AmdIm2ColSpec)
    taller = dataclasses.replace(spec, in_h=spec.in_h + 1)  # reads a row past the input
    before = len(card.sent)
    with pytest.raises(MemoryAccessBoundsError):
        gpu.run_amd_im2col(taller)
    gpu.free(spec.out_va)
    with pytest.raises(AllocationNotFoundError):
        gpu.run_amd_im2col(spec)
    assert card.sent[before:] == []


@pytest.mark.skipif(not _image_built(), reason=f"build the compiler image: {BUILD_COMMAND}")
@pytest.mark.parametrize("operation", list(Im2Col), ids=lambda o: o.name)
def test_each_im2col_kernel_compiles_with_amds_layout_and_block(
    operation: AmdIm2ColOperation,
) -> None:
    signature = amd_im2col.AmdIm2ColSignature(operation, F, F)
    kernel = amd_kernel(f"{operation.value}_kernel", amd_im2col.im2col_kernel_source(signature))
    assert problems(_im2col_family(operation), kernel) == []


def test_on_the_stand_in_each_im2col_operation_gives_cpu_pytorchs_answer(
    stand_in: tuple[NvMemoryContext, Any],
) -> None:
    # The values are on the 1/4 grid: unfold, fold, the layouts and the bias are exact; the
    # pools divide, and are compared at float32's own tolerance.
    gpu, model = stand_in
    launches = Launches(
        lambda spec: amd_im2col.im2col_kernargs(_segment(amd_im2col.AMD_IM2COL_KERNARG_SIZE), spec),
        amd_im2col.im2col_launch,
        CoverageReference.run_im2col,
    )
    for operation in Im2Col:
        entry = f"{operation.value}_kernel"
        signature = amd_im2col.AmdIm2ColSignature(operation, F, F)
        kernel = amd_kernel(entry, amd_im2col.im2col_kernel_source(signature))
        model.register(entry, _compiled(kernel), launches.emulate)
    for seed, (name, shape) in enumerate(sorted(IM2COL_SPECS.items())):
        spec = _on(gpu, shape)
        logical = _grid(math.prod(im2col_input_shape(spec)), seed).view(im2col_input_shape(spec))
        stored = logical
        if spec.in_strides is not None:  # channels-last: (N, C, H, W) stored as (N, H, W, C)
            stored = logical.permute(0, 2, 3, 1)
        gpu.write_va(spec.in_va, stored.contiguous().numpy().tobytes())
        bias = _grid(12, 99)
        if isinstance(spec, AmdConvLayoutSpec) and spec.bias_va:
            gpu.write_va(spec.bias_va, bias[: 1 + (spec.channels - 1) * 2].numpy().tobytes())
        launches.specs.append(spec)
        gpu.run_amd_im2col(spec)
        got = _get(gpu, spec.out_va, spec.output_elements, torch.float32)
        want = im2col_expected(spec, logical, bias)
        if isinstance(spec, AmdPool2dSpec):
            torch.testing.assert_close(got, want.float(), msg=name)
        else:
            assert torch.equal(got, want), name
    assert launches.specs == []
    gpu.close()


# -- run_amd_scatter -------------------------------------------------------------------------
Scatter = AmdScatterOperation
REDUCTIONS = [op for op in Scatter if op is not Scatter.SCATTER_SRC]  # the AMD operation table's
# (operation, dtype, include_self): every operation of the AMD table, in each dtype it takes but
# the 16-bit floats, and each reduction without self.
SCATTER_CASES = [
    *[(Scatter.SCATTER_SRC, dtype, True) for dtype in (F, I64, I32, U8, B)],
    *[(op, dtype, True) for op in REDUCTIONS for dtype in (F, I64, I32)],
    *[(op, F, False) for op in REDUCTIONS if op is not Scatter.SCATTER_ADD],
]
SCATTER_IDS = [f"{o.name} {d.name}{'' if s else ' without self'}" for o, d, s in SCATTER_CASES]


def _scatter_spec(  # noqa: PLR0913, PLR0917 - one scatter, as _coverage._scatter_common builds it
    gpu: NvMemoryContext,
    operation: AmdScatterOperation,
    dtype: AmdElementwiseDType,
    include_self: bool,
    out_sizes: tuple[int, int] = (4, 6),
    idx_sizes: tuple[int, int] = (3, 9),
    *,
    error_word: bool = False,
) -> AmdScatterSpec:
    """Return a scatter along dim 1 of contiguous 2-D tensors, its workspace allocated."""
    size = dtype.element_size
    outs, indices = math.prod(out_sizes), math.prod(idx_sizes)  # an empty one still has a block
    output = AmdGenericOperand(gpu.allocate(max(outs * size, 8)), dtype, (out_sizes[1], 1))
    index = AmdGenericOperand(gpu.allocate(max(indices * 8, 8)), I64, (idx_sizes[1], 1))
    src = AmdGenericOperand(gpu.allocate(max(indices * size, 8)), dtype, (idx_sizes[1], 1))
    probe = AmdScatterSpec(operation, 1, out_sizes, idx_sizes, output, index, src, include_self)
    acc, count = amd_scatter.scatter_workspace_sizes(probe)
    return dataclasses.replace(
        probe,
        acc_va=gpu.allocate(acc) if acc else 0,
        count_va=gpu.allocate(count) if count else 0,
        error_va=gpu.allocate(4) if error_word else 0,
    )


def _scatter_entry(operation: AmdScatterOperation) -> str:
    return "scatter_src_kernel" if operation is Scatter.SCATTER_SRC else "scatter_reduce_kernel"


def _scatter_launch(spec: AmdScatterSpec) -> tuple[Any, bytes, tuple[int, ...], tuple[int, ...]]:
    """Return the kernel, bytes, grid and block the AMD path launches for ``spec``."""
    signature = amd_scatter.scatter_signature(spec)
    kernel = amd_kernel(
        _scatter_entry(spec.operation), amd_scatter.scatter_kernel_source(signature)
    )
    args = amd_scatter.scatter_kernargs(_segment(amd_scatter.AMD_SCATTER_KERNARG_SIZE), spec)
    threads, local = amd_scatter.scatter_launch(spec)
    return kernel, args, (threads // local, 1, 1), (local, 1, 1)


@pytest.mark.parametrize(("operation", "dtype", "include_self"), SCATTER_CASES, ids=SCATTER_IDS)
def test_run_amd_scatter_queues_the_amd_bytes_grid_and_block(
    card: Card,
    gpu: NvMemoryContext,
    operation: AmdScatterOperation,
    dtype: AmdElementwiseDType,
    include_self: bool,
) -> None:
    spec = _scatter_spec(gpu, operation, dtype, include_self, error_word=dtype is I64)
    card.sent.clear()
    gpu.run_amd_scatter(spec)
    kernel, args, grid, block = _scatter_launch(spec)
    assert card.sent == [("bound", kernel.name), ("enqueue", kernel, args, grid, block)]
    assert len(args) == amd_scatter.AMD_SCATTER_KERNARG_SIZE == 248
    assert (grid, block) == ((3, 1, 1), (32, 1, 1))  # a block of 32 per outer row
    assert card.queued == 1


def test_one_scatter_kernel_is_built_per_entry_and_dtype(card: Card, gpu: NvMemoryContext) -> None:
    for operation, dtype in [(Scatter.SCATTER_SRC, F), (Scatter.REDUCE_SUM, F)] * 2 + [
        (Scatter.REDUCE_AMAX, F),  # the reduction is in the bytes: the same kernel
        (Scatter.SCATTER_ADD, I64),
    ]:
        gpu.run_amd_scatter(_scatter_spec(gpu, operation, dtype, True))
    built = [s[1] for s in card.sent if s[0] == "bound"]
    assert built == ["scatter_src_kernel", "scatter_reduce_kernel", "scatter_reduce_kernel"]


@pytest.mark.parametrize(
    ("out_sizes", "idx_sizes"), [((4, 6), (3, 0)), ((4, 6), (0, 9)), ((4, 0), (3, 9))],
    ids=["no index along dim", "no outer row", "no output along dim"],
)  # fmt: skip
@pytest.mark.parametrize("dtype", [F, F16], ids=["FP32", "FP16"])
def test_a_scatter_with_nothing_to_do_checks_its_spans_and_launches_nothing_as_the_amd_path(
    card: Card,
    gpu: NvMemoryContext,
    out_sizes: tuple[int, int],
    idx_sizes: tuple[int, int],
    dtype: AmdElementwiseDType,
) -> None:
    # MemoryContext validates and checks the spans, then returns before building a kernel when
    # there is no index or no output along dim: nothing is refused for its dtype either, as no
    # kernel is needed. A span outside every live allocation is still refused.
    for operation in (Scatter.SCATTER_SRC, Scatter.REDUCE_SUM):
        spec = _scatter_spec(gpu, operation, dtype, True, out_sizes, idx_sizes)
        before = len(card.sent)
        gpu.run_amd_scatter(spec)
        assert card.sent[before:] == []
        gpu.free(spec.output.va)
        with pytest.raises(AllocationNotFoundError):
            gpu.run_amd_scatter(spec)


@pytest.mark.parametrize(
    ("operation", "dtype"),
    [(Scatter.SCATTER_SRC, F16), (Scatter.SCATTER_SRC, BF16), (Scatter.REDUCE_MEAN, BF16)],
    ids=["src FP16", "src BF16", "mean BF16"],
)
def test_16_bit_float_scatters_are_refused_by_name_with_nothing_sent(
    card: Card, gpu: NvMemoryContext, operation: AmdScatterOperation, dtype: AmdElementwiseDType
) -> None:
    spec = _scatter_spec(gpu, operation, dtype, True)
    before = len(card.sent)
    with pytest.raises(NvUnsupportedError) as raised:
        gpu.run_amd_scatter(spec)
    for word in ("run_amd_scatter", operation.name, dtype.value, "NVIDIA cards"):
        assert word in str(raised.value)
    assert card.sent[before:] == []


def test_a_scatter_naming_memory_outside_every_live_allocation_is_refused(
    card: Card, gpu: NvMemoryContext
) -> None:
    spec = _scatter_spec(gpu, Scatter.REDUCE_SUM, F, True)
    wider = dataclasses.replace(spec, idx_sizes=(4, 9))  # an index row past the index
    before = len(card.sent)
    with pytest.raises(MemoryAccessBoundsError):
        gpu.run_amd_scatter(wider)
    gpu.free(spec.count_va)
    with pytest.raises(AllocationNotFoundError):
        gpu.run_amd_scatter(spec)
    assert card.sent[before:] == []


def test_after_a_failed_flush_each_family_here_is_refused_with_nothing_sent(
    card: Card, gpu: NvMemoryContext
) -> None:
    scan = _scan_spec(gpu, CUMSUM, F, F, 2, 5)
    compact = _compact_spec(gpu, NONZERO, B, None, (9,))
    im2col = _on(gpu, IM2COL_SPECS["im2col"])
    scatter = _scatter_spec(gpu, Scatter.SCATTER_ADD, F, True)
    card.broken = "a flush that did not finish"
    before = len(card.sent)
    for call in (
        lambda: gpu.run_amd_scan(scan),
        lambda: gpu.run_amd_compact(compact),
        lambda: gpu.run_amd_im2col(im2col),
        lambda: gpu.run_amd_scatter(scatter),
    ):
        with pytest.raises(NvLaunchError, match="reset the card"):
            call()
    assert card.sent[before:] == []


def _scatter_family(operation: AmdScatterOperation, dtype: AmdElementwiseDType) -> Family:
    # 32 indices and 32 values in shared memory: the element, or (reductions) its accumulator.
    held = dtype if operation is Scatter.SCATTER_SRC else amd_scatter.scatter_compute_dtype(dtype)
    shared = 32 * 8 + 32 * held.element_size
    entry = _scatter_entry(operation)
    return Family(entry, amd_scatter._KERNARG_FORMAT, True, 32, shared)


@pytest.mark.skipif(not _image_built(), reason=f"build the compiler image: {BUILD_COMMAND}")
@pytest.mark.parametrize(
    ("operation", "dtype"),
    [(Scatter.SCATTER_SRC, d) for d in (F, I64, I32, U8, B)]
    + [(Scatter.REDUCE_SUM, d) for d in (F, I64, I32)],
    ids=lambda value: value.name,
)
def test_each_scatter_kernel_compiles_with_amds_layout_block_and_shared_memory(
    operation: AmdScatterOperation, dtype: AmdElementwiseDType
) -> None:
    family = _scatter_family(operation, dtype)
    signature = amd_scatter.AmdScatterSignature(operation is not Scatter.SCATTER_SRC, dtype)
    kernel = amd_kernel(family.entry, amd_scatter.scatter_kernel_source(signature))
    assert problems(family, kernel) == []
    assert family.shared_bytes <= amd_scatter.AMD_SCATTER_MAX_LDS_BYTES


def _scatter_values(dtype: AmdElementwiseDType, count: int, seed: int) -> torch.Tensor:
    """Values whose sums, products and means are exact: +-1, +-2, +-0.5 (+-1, +-2 for integers)."""
    generator = torch.Generator().manual_seed(seed)
    if dtype in (B, U8):
        return torch.randint(0, 2 if dtype is B else 250, (count,), generator=generator).to(
            _TORCH[dtype]
        )
    pool = torch.tensor([1.0, -1.0, 2.0, -2.0] + ([0.5, -0.5] if dtype is F else []))
    return pool[torch.randint(0, len(pool), (count,), generator=generator)].to(_TORCH[dtype])


_MODES = {
    Scatter.REDUCE_SUM: "sum",
    Scatter.REDUCE_PROD: "prod",
    Scatter.REDUCE_AMAX: "amax",
    Scatter.REDUCE_AMIN: "amin",
    Scatter.REDUCE_MEAN: "mean",
}


def scatter_expected(  # noqa: PLR0913, PLR0917 - one scatter's inputs, as torch takes them
    operation: AmdScatterOperation,
    out: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    src: torch.Tensor,
    include_self: bool,
) -> torch.Tensor:
    """CPU PyTorch's answer: ``scatter``, ``scatter_add`` or ``scatter_reduce`` on copies."""
    if operation is Scatter.SCATTER_SRC:
        return out.clone().scatter_(dim, index, src)
    if operation is Scatter.SCATTER_ADD:
        return out.clone().scatter_add_(dim, index, src)
    mode = _MODES[operation]
    return out.clone().scatter_reduce_(dim, index, src, mode, include_self=include_self)


@pytest.mark.parametrize("duplicates", [False, True], ids=["distinct", "duplicates"])
def test_on_the_stand_in_each_scatter_gives_cpu_pytorchs_answer(
    stand_in: tuple[NvMemoryContext, Any],
    duplicates: bool,
) -> None:
    # Three rows of 40 indices into 64 places (distinct: a permutation's first 40; duplicates:
    # 40 draws from 6 places), along dim 1. A duplicate index's updates are applied one after
    # another in index order (thread 0 of the row's block): SCATTER_SRC keeps the last, as CPU
    # PyTorch's loop does, and the reductions are exact on these values in any order.
    gpu, model = stand_in
    launches = Launches(
        lambda spec: amd_scatter.scatter_kernargs(
            _segment(amd_scatter.AMD_SCATTER_KERNARG_SIZE), spec
        ),
        amd_scatter.scatter_launch,
        CoverageReference.run_scatter,
    )
    for operation, dtype, _self in SCATTER_CASES:
        family = _scatter_family(operation, dtype)
        signature = amd_scatter.AmdScatterSignature(operation is not Scatter.SCATTER_SRC, dtype)
        kernel = amd_kernel(family.entry, amd_scatter.scatter_kernel_source(signature))
        model.register(family.entry, _compiled(kernel), launches.emulate)
    generator = torch.Generator().manual_seed(int(duplicates))
    if duplicates:
        index = torch.randint(0, 6, (3, 40), generator=generator)
    else:
        index = torch.stack([torch.randperm(64, generator=generator)[:40] for _ in range(3)])
    for seed, (operation, dtype, include_self) in enumerate(SCATTER_CASES):
        out = _scatter_values(dtype, 3 * 64, 2 * seed).view(3, 64)
        src = _scatter_values(dtype, 3 * 40, 2 * seed + 1).view(3, 40)
        spec = _scatter_spec(gpu, operation, dtype, include_self, (3, 64), (3, 40))
        for va, values in ((spec.output.va, out), (spec.index.va, index), (spec.src.va, src)):
            gpu.write_va(va, values.contiguous().view(torch.uint8).numpy().tobytes())
        launches.specs.append(spec)
        gpu.run_amd_scatter(spec)
        got = _get(gpu, spec.output.va, 3 * 64, _TORCH[dtype]).view(3, 64)
        want = scatter_expected(operation, out, 1, index, src, include_self)
        assert torch.equal(got, want), (operation, dtype, include_self)
    assert launches.specs == []
    gpu.close()
