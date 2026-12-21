"""``NvMemoryContext``'s kernel families from Part 2 on the RTX 4090, off the card.

``run_amd_random``, ``run_amd_elementwise``'s FP32 operations and the elementwise-spec families
(``run_amd_matmul`` to ``run_amd_spec_operation``, all in ``nv_elementwise_calls``) and
``run_amd_sort`` (``nv_coverage_calls``) on the two stand-ins ``test_nv_memory_context`` uses. On
``Card``, which records and runs nothing: each launch is the AMD path's own bytes, grid and block
(worked out here with the AMD modules' functions), queued, not flushed; one kernel is built per
operation and shape, and a repeat builds none; a zero-element call is refused as the AMD path's
validators refuse it, in their words; FP16 and BF16 (and the elementwise INT64 ADD) are refused
by name; nothing is sent before a refusal, nor after a failed flush. On the recorded boot and the
stand-in card (``CHESTNUT_NV_BOOT_TRACE``, the kernels compiled by ``nvcc`` in Docker or cached),
a real ``NvContext`` underneath: each kernel compiles with the AMD layout, block and shared
memory, and the stand-in runs a host model of each kernel on the bytes that reached constants
buffer 0: ``tests/fakes/random_reference.py`` for the generator,
``tests/fakes/coverage_reference.py``'s ``run_sort`` for the sort and
``tests/fakes/elementwise_reference.py`` (CPU PyTorch) for the elementwise operations. A pass
there says the right spec reached the card in the right bytes and order; it says nothing about
the card's own arithmetic, which ``tests/e2e/test_nvidia_sample_hardware.py`` and
``tests/e2e/test_nvidia_elementwise_spec_hardware.py`` check on the card.

Argument bytes of the wrong length cannot arise here: every method packs them from a validated
spec with the AMD packer (224 bytes for sort, the 48-byte elementwise struct), and the launch
refuses any other length against nvcc's parameter block (``test_nv_amd_kernels``).
"""

import math
import re
import struct
from dataclasses import dataclass
from typing import Any

import pytest
import torch

from chestnut_runtime import amd_sort, amd_vector, nv_kernels
from chestnut_runtime.amd_generic import AmdGenericOperand
from chestnut_runtime.amd_sort import AmdSortOperation, AmdSortSpec
from chestnut_runtime.amd_vector import (
    AmdConvSpec,
    AmdElementwiseDType,
    AmdElementwiseOperation,
    AmdMatmulSpec,
    AmdRandomSpec,
)
from chestnut_runtime.memory_context import AllocationNotFoundError, MemoryAccessBoundsError
from chestnut_runtime.nv_compute import NvLaunchError
from chestnut_runtime.nv_context import NvContextError
from chestnut_runtime.nv_kernels import NvKernelSource, amd_kernel
from chestnut_runtime.nv_memory_context import NvMemoryContext, NvUnsupportedError
from chestnut_runtime.nv_unsupported import NvUnsupportedOperations
from tests.fakes import elementwise_reference, random_reference
from tests.fakes.coverage_reference import CoverageReference
from tests.unit.runtime.test_nv_amd_kernels import Family, _compiled, problems
from tests.unit.runtime.test_nv_kernels import BUILD_COMMAND, _image_built
from tests.unit.runtime.test_nv_memory_context import PAGE, Card

F, F16, BF16 = AmdElementwiseDType.FP32, AmdElementwiseDType.FP16, AmdElementwiseDType.BF16
I64, I32, U8, B = (
    AmdElementwiseDType.INT64,
    AmdElementwiseDType.INT32,
    AmdElementwiseDType.UINT8,
    AmdElementwiseDType.BOOL,
)
UNIFORM, NORMAL = AmdElementwiseOperation.RANDOM_UNIFORM, AmdElementwiseOperation.RANDOM_NORMAL
LDS, INIT, MERGE, SCATTER = (
    AmdSortOperation.SORT_LDS,
    AmdSortOperation.SORT_BLOCK_INIT,
    AmdSortOperation.SORT_MERGE_PASS,
    AmdSortOperation.SORT_SCATTER_OUT,
)
KEYS = (F, I64, I32, U8, B)  # every sort key dtype but the 16-bit floats
_PARAMETERS_AT = 0x160  # where nvcc's kernels find their parameters in constants buffer 0
_TORCH = {
    F: torch.float32,
    I64: torch.int64,
    I32: torch.int32,
    U8: torch.uint8,
    B: torch.bool,
}


@pytest.fixture
def card() -> Card:
    return Card()


@pytest.fixture
def gpu(card: Card) -> NvMemoryContext:
    return NvMemoryContext.on(card)  # ty: ignore[invalid-argument-type]


def _segment(size: int) -> Any:  # noqa: ANN401 - stands in for AmdKernelImage
    return type("Segment", (), {"kernarg_segment_size": size})()


# -- the lists: what nv_unsupported refuses ---------------------------------------------------
WORKING_HERE = (
    "run_amd_random",
    "run_amd_sort",
    "run_amd_matmul",
    "run_amd_row_add",
    "run_amd_column_sum",
    "run_amd_conv2d",
    "run_amd_max_pool",
    "run_amd_max_pool_with_indices",
    "run_amd_avg_pool",
    "run_amd_batch_norm",
    "run_amd_spec_operation",
)


def test_the_families_here_are_no_longer_refusals() -> None:
    for name in WORKING_HERE:
        assert name not in vars(NvUnsupportedOperations), name
        assert getattr(NvMemoryContext, name) is not getattr(NvUnsupportedOperations, name, None)


# -- run_amd_random on the recording card -----------------------------------------------------
@pytest.mark.parametrize("operation", [UNIFORM, NORMAL], ids=["uniform", "normal"])
def test_run_amd_random_queues_the_amd_bytes_grid_and_block(
    card: Card, gpu: NvMemoryContext, operation: AmdElementwiseOperation
) -> None:
    out = gpu.allocate(130 * 4)
    card.sent.clear()
    seed, offset = 0xFEDCBA9876543210, (1 << 64) - 3  # the sum wraps at 64 bits on the card
    gpu.run_amd_random(operation, out, 130, AmdRandomSpec(seed, offset))
    source = amd_vector._elementwise_kernel_source(operation, dtype=F)
    args = struct.pack("<QQQIfQQ", out, out, out, 130, 1.0, seed, offset)
    assert card.sent == [
        ("bound", "elementwise"),
        ("enqueue", amd_kernel("elementwise", source), args, (3, 1, 1), (64, 1, 1)),
    ]
    assert card.queued == 1  # queued, not flushed
    gpu.run_amd_random(operation, out, 7, AmdRandomSpec(1, 2))
    assert [s[0] for s in card.sent].count("bound") == 1  # one kernel per operation


def test_run_amd_random_refuses_what_memory_context_refuses_with_nothing_sent(
    card: Card, gpu: NvMemoryContext
) -> None:
    out = gpu.allocate(64 * 4)
    pooled = gpu.allocate(64 * 4)
    gpu.free(pooled)
    before = len(card.sent)
    with pytest.raises(ValueError, match=r"^Random generation does not support"):
        gpu.run_amd_random(AmdElementwiseOperation.ADD, out, 64, AmdRandomSpec(1, 2))
    # Zero elements: the AMD path's own validator, in its words (Review Focus 1).
    with pytest.raises(ValueError, match=r".") as amd:
        amd_vector._elementwise_operands(
            UNIFORM, out, None, out, 0, random_spec=AmdRandomSpec(1, 2)
        )
    with pytest.raises(ValueError, match=r".") as nv:
        gpu.run_amd_random(UNIFORM, out, 0, AmdRandomSpec(1, 2))
    assert str(nv.value) == str(amd.value)
    with pytest.raises(ValueError, match="u64"):
        gpu.run_amd_random(UNIFORM, out, 64, AmdRandomSpec(-1, 0))
    with pytest.raises(MemoryAccessBoundsError):
        gpu.run_amd_random(UNIFORM, out, 65, AmdRandomSpec(1, 2))
    with pytest.raises(AllocationNotFoundError):
        gpu.run_amd_random(NORMAL, pooled, 64, AmdRandomSpec(1, 2))
    assert card.sent[before:] == []


# -- run_amd_sort on the recording card -------------------------------------------------------
def _sort_spec(  # noqa: PLR0913 - one spec per opcode, as _coverage.py builds them
    gpu: NvMemoryContext,
    operation: AmdSortOperation,
    dtype: AmdElementwiseDType,
    width: int,
    rows: int = 3,
    *,
    descending: bool = False,
) -> AmdSortSpec:
    """Allocate what ``operation`` reads and writes for ``rows`` rows of ``width`` keys."""
    size = dtype.element_size
    source = AmdGenericOperand(gpu.allocate(rows * width * size), dtype, (width,))
    values = AmdGenericOperand(gpu.allocate(rows * width * size), dtype, (width,))
    indices = AmdGenericOperand(gpu.allocate(rows * width * 8), I64, (width,))
    if operation is LDS:
        return AmdSortSpec(
            LDS, (rows,), source, width, descending=descending, out_values=values,
            out_indices=indices,
        )  # fmt: skip
    keys = [gpu.allocate(rows * width * size) for _ in range(2)]
    index = [gpu.allocate(rows * width * 8) for _ in range(2)]
    if operation is INIT:
        return AmdSortSpec(
            INIT, (rows,), source, width, descending=descending, keys_dst_va=keys[0],
            idx_dst_va=index[0],
        )  # fmt: skip
    if operation is MERGE:
        return AmdSortSpec(
            MERGE, (rows,), source, width, descending=descending, run_width=512,
            keys_src_va=keys[0], idx_src_va=index[0], keys_dst_va=keys[1], idx_dst_va=index[1],
        )  # fmt: skip
    return AmdSortSpec(
        SCATTER, (rows,), source, width, descending=descending, out_values=values,
        out_indices=indices, keys_src_va=keys[0], idx_src_va=index[0],
    )  # fmt: skip


_CASES = [(LDS, 1), (LDS, 65), (LDS, 512), (INIT, 513), (MERGE, 513), (SCATTER, 513)]


@pytest.mark.parametrize("dtype", KEYS, ids=[k.name for k in KEYS])
@pytest.mark.parametrize(("operation", "width"), _CASES, ids=[f"{o.name} {w}" for o, w in _CASES])
def test_run_amd_sort_queues_the_amd_bytes_grid_and_block(
    card: Card,
    gpu: NvMemoryContext,
    operation: AmdSortOperation,
    width: int,
    dtype: AmdElementwiseDType,
) -> None:
    spec = _sort_spec(gpu, operation, dtype, width, descending=width == 65)
    card.sent.clear()
    gpu.run_amd_sort(spec)
    launched = amd_sort.coalesce_sort_spec(spec) if operation is LDS else spec
    args = amd_sort.sort_kernargs(_segment(amd_sort.AMD_SORT_KERNARG_SIZE), launched)
    threads, local = amd_sort.sort_launch(launched)
    kernel = amd_kernel("sort_kernel", amd_sort.sort_kernel_source(dtype))
    assert local == 256
    assert card.sent == [
        ("bound", "sort_kernel"),
        ("enqueue", kernel, args, (threads // 256, 1, 1), (256, 1, 1)),
    ]
    assert len(args) == 224
    # SORT_LDS: one block a row; the others: one a 512-key tile of each row.
    assert threads // 256 == (3 if operation is LDS else 6)
    assert card.queued == 1


def test_one_sort_kernel_is_built_per_key_dtype(card: Card, gpu: NvMemoryContext) -> None:
    for dtype in (F, F, I64, F):
        gpu.run_amd_sort(_sort_spec(gpu, LDS, dtype, 65))
    assert [s for s in card.sent if s[0] == "bound"] == [("bound", "sort_kernel")] * 2


def test_a_zero_element_sort_is_refused_as_the_amd_path_refuses_it_with_nothing_sent(
    card: Card, gpu: NvMemoryContext
) -> None:
    va = gpu.allocate(PAGE)
    out = AmdGenericOperand(va, F, (4,))
    index = AmdGenericOperand(va + 64, I64, (4,))
    before = len(card.sent)
    for spec in (
        AmdSortSpec(LDS, (0,), out, 4, out_values=out, out_indices=index),
        AmdSortSpec(LDS, (1,), out, 0, out_values=out, out_indices=index),
    ):
        with pytest.raises(ValueError, match=r".") as amd:
            amd_sort.validate_sort_spec(spec)
        with pytest.raises(ValueError, match=r".") as nv:
            gpu.run_amd_sort(spec)
        assert str(nv.value) == str(amd.value)
    assert card.sent[before:] == []


@pytest.mark.parametrize("dtype", [F16, BF16], ids=["FP16", "BF16"])
def test_16_bit_float_sort_keys_are_refused_by_name_with_nothing_sent(
    card: Card, gpu: NvMemoryContext, dtype: AmdElementwiseDType
) -> None:
    spec = _sort_spec(gpu, LDS, dtype, 65)
    before = len(card.sent)
    with pytest.raises(NvUnsupportedError) as raised:
        gpu.run_amd_sort(spec)
    for name in ("run_amd_sort", "SORT_LDS", dtype.value, "NVIDIA cards"):
        assert name in str(raised.value)
    assert card.sent[before:] == []


def test_a_sort_naming_memory_outside_every_live_allocation_is_refused(
    card: Card, gpu: NvMemoryContext
) -> None:
    spec = _sort_spec(gpu, LDS, F, 65)
    longer = _sort_spec(gpu, LDS, F, 65, rows=4)
    assert spec.out_values is not None
    gpu.free(spec.out_values.va)
    before = len(card.sent)
    with pytest.raises(AllocationNotFoundError):
        gpu.run_amd_sort(spec)
    wider = AmdSortSpec(
        LDS, (4,), longer.source, 66, out_values=longer.out_values, out_indices=longer.out_indices,
        out_val_sort_stride=1, output_k=66,
    )  # fmt: skip
    with pytest.raises(MemoryAccessBoundsError):
        gpu.run_amd_sort(wider)
    assert card.sent[before:] == []


# -- compiled by nvcc ------------------------------------------------------------------------
def _sort_family(dtype: AmdElementwiseDType) -> Family:
    # 512 keys and 512 indices in shared memory; a key is held in 4 bytes unless it is 64-bit.
    key = 8 if dtype is I64 else 4
    shared = amd_sort.AMD_SORT_BLOCK_ELEMENTS * (key + 8)
    return Family("sort_kernel", amd_sort._KERNARG_FORMAT, True, 256, shared)


ELEMENTWISE = Family("elementwise", "<QQQIfQQ", False, 64, 0)


@pytest.mark.skipif(not _image_built(), reason=f"build the compiler image: {BUILD_COMMAND}")
@pytest.mark.parametrize("dtype", KEYS, ids=[k.name for k in KEYS])
def test_each_sort_kernel_compiles_with_amds_layout_block_and_shared_memory(
    dtype: AmdElementwiseDType,
) -> None:
    kernel = amd_kernel("sort_kernel", amd_sort.sort_kernel_source(dtype))
    assert problems(_sort_family(dtype), kernel) == []
    assert _sort_family(I64).shared_bytes == amd_sort.AMD_SORT_LDS_BYTES  # AMD's is the largest


@pytest.mark.skipif(not _image_built(), reason=f"build the compiler image: {BUILD_COMMAND}")
@pytest.mark.parametrize("operation", [UNIFORM, NORMAL], ids=["uniform", "normal"])
def test_each_random_kernel_compiles_with_amds_layout_and_block(
    operation: AmdElementwiseOperation,
) -> None:
    kernel = amd_kernel("elementwise", amd_vector._elementwise_kernel_source(operation, dtype=F))
    assert problems(ELEMENTWISE, kernel) == []


# -- on the stand-in card, a real NvContext underneath -----------------------------------------
@pytest.fixture
def stand_in(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> tuple[NvMemoryContext, Any]:  # noqa: ANN401
    from tests.unit.runtime.test_nv_context import context_on_the_stand_in  # noqa: PLC0415

    context, model = context_on_the_stand_in(monkeypatch, tmp_path)  # skips without the trace
    return NvMemoryContext.on(context), model


def _random_model(operation: AmdElementwiseOperation, launched: list[bytes]) -> Any:  # noqa: ANN401
    """Return what the random kernel writes, by ``random_reference``, from the launch's bytes."""
    values = random_reference.uniform if operation is UNIFORM else random_reference.normal

    def emulate(model: Any, constants: bytes, grid: list[int], block: list[int]) -> None:  # noqa: ANN401
        launched.append(constants)
        _a, _b, out, n, _alpha, seed, offset = struct.unpack_from("<QQQIfQQ", constants, 0x160)
        assert (block[0], grid[0] * block[0] >= n) == (64, True), "too few threads"
        model.va_write(out, struct.pack(f"<{n}f", *values(seed, offset, n)))

    return emulate


@pytest.mark.parametrize("operation", [UNIFORM, NORMAL], ids=["uniform", "normal"])
def test_on_the_stand_in_random_numbers_are_the_generators_for_the_seed_and_offset(
    stand_in: tuple[NvMemoryContext, Any], operation: AmdElementwiseOperation
) -> None:
    gpu, model = stand_in
    kernel = amd_kernel("elementwise", amd_vector._elementwise_kernel_source(operation, dtype=F))
    launched: list[bytes] = []
    model.register("elementwise", _compiled(kernel), _random_model(operation, launched))
    count = 10_007  # 157 blocks of 64, the last one partly used
    out = gpu.allocate(count * 4)
    seed, offset = 20261220, 3 * count
    gpu.run_amd_random(operation, out, count, AmdRandomSpec(seed, offset))
    assert launched == []  # queued
    values = struct.unpack(f"<{count}f", gpu.read_va(out, count * 4))  # the read flushes
    (constants,) = launched
    assert constants[_PARAMETERS_AT : _PARAMETERS_AT + 48] == struct.pack(
        "<QQQIfQQ", out, out, out, count, 1.0, seed, offset
    )
    assert struct.unpack_from("<6I", constants) == (64, 1, 1, 157, 1, 1)
    if operation is UNIFORM:
        # Exact: each value is a float32 the host model makes bit for bit.
        assert list(values) == random_reference.uniform(seed, offset, count)
        assert min(values) >= 0.0
        assert max(values) < 1.0
    else:
        # Not exact on the card: its logf, sqrtf and cosf are CUDA's, whose last bits are not
        # the host's. Bounds that any correct generator meets for 10,007 draws (the standard
        # errors are 0.01 for the mean and 0.014 for the variance), and the range Box-Muller on
        # 24-bit uniforms can reach (|z| <= sqrt(-2 ln 2**-24) = 5.77).
        mean = math.fsum(values) / count
        variance = math.fsum((v - mean) ** 2 for v in values) / (count - 1)
        assert abs(mean) < 0.05
        assert abs(variance - 1.0) < 0.07
        assert max(abs(v) for v in values) <= 5.78
        assert all(math.isfinite(v) for v in values)
    gpu.close()


def _key_bits(dtype: AmdElementwiseDType) -> str:
    return {F: "f", I64: "q", I32: "i", U8: "B", B: "?"}[dtype]


def _sort_model(dtype: AmdElementwiseDType, launched: list[AmdSortSpec]) -> Any:  # noqa: ANN401
    """Return what the sort kernel writes: ``run_sort`` on the spec the launch's bytes carry."""

    def emulate(model: Any, constants: bytes, grid: list[int], block: list[int]) -> None:  # noqa: ANN401
        fields = struct.unpack_from(amd_sort._KERNARG_FORMAT, constants, _PARAMETERS_AT)
        out_val, out_idx, src, keys_src, idx_src, keys_dst, idx_dst = fields[:7]
        extent, output_k, in_stride, val_stride, idx_stride, run_width = fields[7:13]
        _outer, _tiles, rank, opcode, descending, _reserved = fields[13:19]
        sizes, src_strides, val_strides, idx_strides = (
            tuple(fields[19 + 6 * i : 19 + 6 * i + rank]) for i in range(4)
        )
        spec = AmdSortSpec(
            AmdSortOperation(opcode),
            sizes,
            AmdGenericOperand(src, dtype, src_strides),
            extent,
            in_stride,
            descending=bool(descending),
            out_values=AmdGenericOperand(out_val, dtype, val_strides) if out_val else None,
            out_val_sort_stride=val_stride,
            out_indices=AmdGenericOperand(out_idx, I64, idx_strides) if out_idx else None,
            out_idx_sort_stride=idx_stride,
            output_k=output_k,
            run_width=run_width,
            keys_src_va=keys_src,
            idx_src_va=idx_src,
            keys_dst_va=keys_dst,
            idx_dst_va=idx_dst,
        )
        threads, local = amd_sort.sort_launch(spec)
        assert (grid[0] * block[0], block[0]) == (threads, local)
        launched.append(spec)
        CoverageReference(model.va_read, model.va_write).run_sort(spec)

    return emulate


def _keys(dtype: AmdElementwiseDType, rows: int, width: int) -> torch.Tensor:
    """Keys with ties everywhere and, for FP32, NaN, both zeros and both infinities."""
    generator = torch.Generator().manual_seed(rows * 1000 + width)
    if dtype is B:
        return torch.randint(0, 2, (rows, width), generator=generator).bool()
    if dtype is F:
        keys = torch.randint(-8, 8, (rows, width), generator=generator).float() / 4
        specials = torch.tensor([math.nan, -0.0, 0.0, math.inf, -math.inf, math.nan])
        keys.view(-1)[: min(keys.numel(), 6)] = specials[: min(keys.numel(), 6)]
        return keys
    low = 0 if dtype is U8 else -(2**62 if dtype is I64 else 2**30)
    pool = torch.randint(low, 255 if dtype is U8 else -low, (7,), generator=generator)
    return pool[torch.randint(0, 7, (rows, width), generator=generator)].to(_TORCH[dtype])


def _sort_on(
    gpu: NvMemoryContext,
    dtype: AmdElementwiseDType,
    keys: torch.Tensor,
    *,
    descending: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sort ``keys`` by the passes ``_coverage._run_sort_core`` makes; return values, indices."""
    rows, width = keys.shape
    size = dtype.element_size
    src = gpu.allocate(rows * width * size)
    gpu.write_va(src, keys.contiguous().numpy().tobytes())
    values = AmdGenericOperand(gpu.allocate(rows * width * size), dtype, (width,))
    indices = AmdGenericOperand(gpu.allocate(rows * width * 8), I64, (width,))
    source = AmdGenericOperand(src, dtype, (width,))
    common: dict[str, Any] = {"descending": descending}
    if width <= amd_sort.AMD_SORT_BLOCK_ELEMENTS:
        gpu.run_amd_sort(
            AmdSortSpec(
                LDS, (rows,), source, width, out_values=values, out_indices=indices, **common
            )
        )
    else:
        keys_va = [gpu.allocate(rows * width * size) for _ in range(2)]
        index_va = [gpu.allocate(rows * width * 8) for _ in range(2)]
        gpu.run_amd_sort(
            AmdSortSpec(
                INIT, (rows,), source, width, keys_dst_va=keys_va[0], idx_dst_va=index_va[0],
                **common,
            )
        )  # fmt: skip
        at = 0
        for run_width in amd_sort.plan_sort_passes(width):
            gpu.run_amd_sort(
                AmdSortSpec(
                    MERGE, (rows,), source, width, run_width=run_width,
                    keys_src_va=keys_va[at], idx_src_va=index_va[at],
                    keys_dst_va=keys_va[1 - at], idx_dst_va=index_va[1 - at], **common,
                )
            )  # fmt: skip
            at = 1 - at
        gpu.run_amd_sort(
            AmdSortSpec(
                SCATTER, (rows,), source, width, out_values=values, out_indices=indices,
                keys_src_va=keys_va[at], idx_src_va=index_va[at], **common,
            )
        )  # fmt: skip
    read = gpu.read_va(values.va, rows * width * size)
    got = torch.frombuffer(bytearray(read), dtype=_TORCH[dtype]).view(rows, width)
    order = struct.unpack(f"<{rows * width}q", gpu.read_va(indices.va, rows * width * 8))
    return got, torch.tensor(order).view(rows, width)


@pytest.mark.parametrize("dtype", KEYS, ids=[k.name for k in KEYS])
def test_on_the_stand_in_each_sort_gives_cpu_pytorchs_stable_sort(
    stand_in: tuple[NvMemoryContext, Any], dtype: AmdElementwiseDType
) -> None:
    # Widths 1, 65 and 512 (one launch, SORT_LDS) and 513 and 1,100 (SORT_BLOCK_INIT, one or two
    # merge passes, SORT_SCATTER_OUT), ascending and descending, against CPU PyTorch's stable
    # sort, which orders ties by index and NaN last ascending, first descending, as the AMD
    # kernel does.
    gpu, model = stand_in
    launched: list[AmdSortSpec] = []
    kernel = amd_kernel("sort_kernel", amd_sort.sort_kernel_source(dtype))
    model.register("sort_kernel", _compiled(kernel), _sort_model(dtype, launched))
    for width in (1, 65, 512, 513, 1100):
        for descending in (False, True):
            keys = _keys(dtype, 2, width)
            values, indices = _sort_on(gpu, dtype, keys, descending=descending)
            expected = torch.sort(keys, dim=-1, descending=descending, stable=True)
            assert torch.equal(indices, expected.indices), (width, descending)
            assert torch.equal(values, expected.values) or (
                dtype is F and torch.equal(values.nan_to_num(7.0), expected.values.nan_to_num(7.0))
            ), (width, descending)
            if dtype is F and width > 1:  # NaN placed as the AMD path places it
                nan_at = 0 if descending else width - 1
                assert values[0, nan_at].isnan(), (width, descending)
    operations = [spec.operation for spec in launched]
    assert operations.count(LDS) == 6
    assert operations.count(MERGE) == 2 * (1 + 2)  # 513: one pass; 1,100: two
    gpu.close()


def test_the_host_models_agree_with_the_kernels_text() -> None:
    # The constants the models hard-code are the kernel text's: the hash, the 24-bit scale and
    # the float32 2*pi; and the sort's argument format is the struct the text declares.
    text = amd_vector._elementwise_kernel_source(UNIFORM, dtype=F)
    assert "chestnut_splitmix64(random_seed + random_offset + i)" in text
    assert "(z >> 40) * 0x1.0p-24f" in text
    assert "6.283185307179586f" in text
    header = nv_kernels.AMD_HEADER.read_text()
    for constant in ("0xBF58476D1CE4E5B9", "0x94D049BB133111EB"):
        assert constant in header
    assert re.search(r"x >> 30U.*x >> 27U.*x >> 31U", header, re.DOTALL)
    assert struct.calcsize(amd_sort._KERNARG_FORMAT) == amd_sort.AMD_SORT_KERNARG_SIZE == 224


# == Task 8: every FP32 operation of the elementwise kernel ===================================
Op = AmdElementwiseOperation
# The operations run_amd_elementwise takes (no spec): the AMD table's, read from it.
SPECLESS = [op for op, info in amd_vector._OPERATIONS.items() if info.spec is None]
UNARY = {op for op in SPECLESS if amd_vector._OPERATIONS[op].unary}


def _args(a: int, b: int, out: int, count: int, alpha: float) -> bytes:
    return struct.pack("<QQQIfQQ", a, b, out, count, alpha, 0, 0)


def _elementwise_kernel(operation: AmdElementwiseOperation, spec: "Spec" = None) -> NvKernelSource:
    matmul = spec if isinstance(spec, AmdMatmulSpec) else None
    conv = spec if isinstance(spec, AmdConvSpec) else None
    source = amd_vector._elementwise_kernel_source(operation, matmul, conv, dtype=F)
    return amd_kernel("elementwise", source)


def test_run_amd_elementwise_takes_every_operation_the_amd_table_gives_it() -> None:
    assert set(SPECLESS) == {
        Op.ADD, Op.MUL, Op.RELU, Op.THRESHOLD_BACKWARD, Op.SUM, Op.SCALAR_MUL, Op.RSQRT,
    }  # fmt: skip


@pytest.mark.parametrize("operation", SPECLESS, ids=[o.name for o in SPECLESS])
def test_run_amd_elementwise_queues_each_fp32_operation_with_the_amd_bytes(
    card: Card, gpu: NvMemoryContext, operation: AmdElementwiseOperation
) -> None:
    a, b, out = (gpu.allocate(130 * 4) for _ in range(3))
    card.sent.clear()
    unary = operation in UNARY
    gpu.run_amd_elementwise(operation, a, None if unary else b, out, 130, 0.5)
    threads = 64 if operation is Op.SUM else 192  # SUM: one block, its first thread adds
    assert card.sent == [
        ("bound", "elementwise"),
        (
            "enqueue",
            _elementwise_kernel(operation),
            _args(a, a if unary else b, out, 130, 0.5),
            (threads // 64, 1, 1),
            (64, 1, 1),
        ),
    ]
    assert card.queued == 1


@pytest.mark.parametrize(
    ("operation", "dtype"),
    [(Op.ADD, F16), (Op.MUL, F16), (Op.RELU, F16), (Op.ADD, I64)],
    ids=["ADD FP16", "MUL FP16", "RELU FP16", "ADD INT64"],
)
def test_elementwise_dtypes_the_amd_table_allows_but_this_card_does_not_are_refused_by_name(
    card: Card,
    gpu: NvMemoryContext,
    operation: AmdElementwiseOperation,
    dtype: Any,  # noqa: ANN401
) -> None:
    va = gpu.allocate(PAGE)
    before = len(card.sent)
    second = None if operation in UNARY else va
    amd_vector._elementwise_operands(operation, va, second, va, 8, dtype=dtype)  # AMD takes it
    with pytest.raises(NvUnsupportedError) as raised:
        gpu.run_amd_elementwise(operation, va, second, va, 8, 1.0, dtype)
    for name in ("run_amd_elementwise", operation.name, dtype.value, "NVIDIA cards"):
        assert name in str(raised.value)
    assert card.sent[before:] == []


def test_elementwise_refusals_are_the_amd_paths_in_its_words_with_nothing_sent(
    card: Card, gpu: NvMemoryContext
) -> None:
    va = gpu.allocate(PAGE)
    before = len(card.sent)
    calls = [
        (Op.SUM, va, None, va, 8),  # SUM must not write over its input
        (Op.RELU, va, va, va + 64, 8),  # a unary operation takes no input b
        (Op.SCALAR_MUL, va, None, va, 8),  # it needs its scalar
        (Op.RSQRT, va, None, va + 4, 8),  # a partial overlap
        (Op.MATMUL, va, va, va + 256, 8),  # needs its spec: TypeError
        (Op.THRESHOLD_BACKWARD, va, va, va, 0),  # zero elements
    ]
    for call in calls:
        with pytest.raises((ValueError, TypeError)) as amd:
            amd_vector._elementwise_operands(*call)
        with pytest.raises((ValueError, TypeError)) as nv:
            gpu.run_amd_elementwise(*call)
        assert (type(nv.value), str(nv.value)) == (type(amd.value), str(amd.value)), call
    with pytest.raises(MemoryAccessBoundsError):
        gpu.run_amd_elementwise(Op.RSQRT, va, None, va, PAGE // 4 + 1)
    assert card.sent[before:] == []


@pytest.mark.skipif(not _image_built(), reason=f"build the compiler image: {BUILD_COMMAND}")
@pytest.mark.parametrize("operation", SPECLESS, ids=[o.name for o in SPECLESS])
def test_each_elementwise_kernel_compiles_with_amds_layout_and_block(
    operation: AmdElementwiseOperation,
) -> None:
    assert problems(ELEMENTWISE, _elementwise_kernel(operation)) == []


Spec = AmdMatmulSpec | AmdConvSpec | None


def _spec_model(  # noqa: ANN202 - the stand-in's emulator type is the fake's
    operation: AmdElementwiseOperation, spec: Spec, launched: list[AmdElementwiseOperation]
):
    """Return what the kernel writes, by ``elementwise_reference``, from the launch's bytes."""

    def emulate(model: Any, constants: bytes, grid: list[int], block: list[int]) -> None:  # noqa: ANN401
        a, b, out, n, alpha, _seed, _offset = struct.unpack_from("<QQQIfQQ", constants, 0x160)
        threads = amd_vector._elementwise_global_threads(operation, n)
        assert (block[0], grid[0] * block[0]) == (64, threads), "not the AMD path's geometry"
        launched.append(operation)
        reference = elementwise_reference.run
        reference(model.va_read, model.va_write, operation, spec, a, b, out, n, alpha)

    return emulate


def _on_stand_in(
    model: Any,  # noqa: ANN401 - the stand-in's model
    calls: list[tuple[AmdElementwiseOperation, Spec]],
) -> list[AmdElementwiseOperation]:
    """Register each (operation, spec)'s compiled kernel on the stand-in with its emulator."""
    launched: list[AmdElementwiseOperation] = []
    for operation, spec in calls:
        kernel = _elementwise_kernel(operation, spec)
        model.register("elementwise", _compiled(kernel), _spec_model(operation, spec, launched))
    return launched


def _put(gpu: NvMemoryContext, values: torch.Tensor) -> int:
    va = gpu.allocate(values.numel() * values.element_size())
    gpu.write_va(va, values.contiguous().numpy().tobytes())
    return va


def _get(gpu: NvMemoryContext, va: int, count: int, dtype: torch.dtype = torch.float32) -> Any:  # noqa: ANN401
    size = torch.empty((), dtype=dtype).element_size()
    return torch.frombuffer(bytearray(gpu.read_va(va, count * size)), dtype=dtype)


def _grid_values(count: int, seed: int) -> torch.Tensor:
    """Multiples of 1/4 in [-4, 4): products and sums of a few hundred are exact in FP32."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-16, 16, (count,), generator=generator).float() / 4


def test_on_the_stand_in_each_elementwise_operation_writes_cpu_pytorchs_answer(
    stand_in: tuple[NvMemoryContext, Any],
) -> None:
    gpu, model = stand_in
    launched = _on_stand_in(model, [(op, None) for op in SPECLESS])
    count = 1000  # 16 blocks of 64, the last one partly used
    a = _grid_values(count, 1)
    a[:3] = torch.tensor([-0.0, math.nan, 0.0])
    b = _grid_values(count, 2)
    for operation in SPECLESS:
        unary = operation in UNARY
        source = a.abs() + 0.25 if operation is Op.RSQRT else a
        a_va, b_va = _put(gpu, source), _put(gpu, b)
        out_count = 1 if operation is Op.SUM else count
        out = gpu.allocate(out_count * 4)
        gpu.run_amd_elementwise(operation, a_va, None if unary else b_va, out, count, -0.5)
        got = _get(gpu, out, out_count)  # the read flushes
        want = elementwise_reference.expected(operation, None, -0.5, source, b, got).values
        assert torch.equal(got.nan_to_num(7.0), want.nan_to_num(7.0)), operation
    assert launched == SPECLESS
    gpu.close()


# == Task 8: the spec families (one elementwise kernel per operation and shape) ===============


@dataclass(frozen=True, slots=True)
class SpecCall:
    """One call of a spec family's method: what it launches, and how it is called."""

    method: str
    operation: AmdElementwiseOperation
    spec: AmdMatmulSpec | AmdConvSpec
    alpha: float = 1.0

    @property
    def unary(self) -> bool:
        return amd_vector._OPERATIONS[self.operation].unary

    @property
    def count(self) -> int:
        return amd_vector._implied_element_count(self.operation, self.spec)

    def __call__(self, gpu: NvMemoryContext, a: int, b: int, out: int) -> None:
        """Call the method with ``a``, ``b`` (where it takes one) and ``out``, in its order."""
        spec, alpha, second = self.spec, self.alpha, None if self.unary else b
        arguments = {
            "run_amd_matmul": (a, b, out, spec),
            "run_amd_conv2d": (a, b, out, spec),
            "run_amd_row_add": (a, b, out, spec, alpha),
            "run_amd_column_sum": (a, out, spec),
            "run_amd_max_pool": (a, out, spec),
            "run_amd_avg_pool": (a, out, spec),
            "run_amd_max_pool_with_indices": (a, out, b, spec),
            "run_amd_batch_norm": (a, b, out, spec, alpha),
            "run_amd_spec_operation": (self.operation, a, second, out, spec, alpha),
        }[self.method]
        getattr(gpu, self.method)(*arguments)


MATMUL_CALLS = [
    SpecCall("run_amd_matmul", Op.MATMUL, AmdMatmulSpec(2, 3, 4, 3, 1, 4, 1)),
    SpecCall("run_amd_matmul", Op.MATMUL, AmdMatmulSpec(2, 3, 4, 5, 1, 1, 4)),  # strided
    SpecCall("run_amd_matmul", Op.MATMUL, AmdMatmulSpec(1, 1, 1, 1, 1, 1, 1)),  # 1x1
    SpecCall("run_amd_row_add", Op.ROW_ADD, AmdMatmulSpec(3, 4, 2, 4, 1, 1, 4), -0.5),
    SpecCall("run_amd_column_sum", Op.COLUMN_SUM, AmdMatmulSpec(3, 4, 2, 4, 1, 1, 4)),
    SpecCall("run_amd_column_sum", Op.COLUMN_SUM, AmdMatmulSpec(5, 7, 7, 1, 5, 1, 1)),  # transposed
]
# AmdConvSpec(batch, in, out, height, width, kernel h, w, stride h, w, padding h, w). It has no
# dilation: the elementwise convolution and pooling kernels have none (dilated convolution goes
# through im2col).
CONV_CALLS = [
    SpecCall("run_amd_conv2d", Op.CONV2D, AmdConvSpec(1, 2, 3, 5, 5, 3, 3, 1, 1, 1, 1)),
    SpecCall("run_amd_conv2d", Op.CONV2D, AmdConvSpec(2, 3, 4, 8, 7, 3, 3, 2, 2, 1, 1)),
    SpecCall("run_amd_conv2d", Op.CONV2D, AmdConvSpec(4, 3, 3, 5, 6, 1, 1, 1, 1, 0, 0)),  # 1x1
    SpecCall("run_amd_conv2d", Op.CONV2D, AmdConvSpec(1, 2, 2, 7, 6, 3, 2, 2, 1, 0, 2)),
    SpecCall("run_amd_conv2d", Op.CONV2D, AmdConvSpec(1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0)),
]
# Pooling specs have as many output channels as input channels (chestnut_py's max_pool_spec).
_POOLS = [
    AmdConvSpec(2, 3, 3, 8, 7, 3, 3, 2, 2, 1, 1),  # overlapping windows, padded
    AmdConvSpec(1, 2, 2, 4, 4, 2, 2, 2, 2, 0, 0),
    AmdConvSpec(2, 2, 2, 5, 6, 2, 3, 1, 2, 1, 1),
    AmdConvSpec(1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0),  # 1x1
]
POOL_CALLS = [
    *(SpecCall("run_amd_max_pool", Op.MAX_POOL, spec) for spec in _POOLS),
    *(SpecCall("run_amd_max_pool_with_indices", Op.MAX_POOL_WITH_INDICES, s) for s in _POOLS),
    *(SpecCall("run_amd_avg_pool", Op.AVG_POOL, spec) for spec in _POOLS),
    SpecCall("run_amd_avg_pool", Op.AVG_POOL, AmdConvSpec(2, 3, 3, 5, 4, 5, 4, 1, 1, 0, 0)),
]
# Batch norm with running statistics (evaluation): a 1x1 kernel, stride 1, no padding; epsilon
# is the alpha. Its training form is three spec operations (BATCH_NORM_STATS, CHANNEL_AFFINE,
# BATCH_NORM_BACKWARD_REDUCE), with run_amd_spec_operation's below.
_NORM = AmdConvSpec(4, 3, 3, 5, 6, 1, 1, 1, 1, 0, 0)
NORM_CALLS = [
    SpecCall("run_amd_batch_norm", Op.BATCH_NORM, _NORM, 1e-5),
    SpecCall(
        "run_amd_batch_norm", Op.BATCH_NORM, AmdConvSpec(1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0), 0.5
    ),
]
# run_amd_spec_operation: every operation the AMD table derives its count from a spec for. The
# convolution gradients at the convolutions' shapes, max pooling's at the pools', and batch
# norm's training form (statistics, the per-channel affine, the backward reduction).
_STATS = AmdConvSpec(4, 3, 3, 5, 6, 1, 1, 1, 1, 0, 0)
_SPEC = "run_amd_spec_operation"
OPERATION_CALLS = [
    SpecCall(_SPEC, Op.MATMUL, AmdMatmulSpec(2, 3, 4, 3, 1, 4, 1)),  # run_amd_matmul's kernel
    # Not the all-ones spec: both gradients are then c[0] = a[0] * b[0], one machine code, which
    # the stand-in (it knows a kernel by its code) cannot tell apart.
    *(SpecCall(_SPEC, Op.CONV2D_BACKWARD_INPUT, c.spec) for c in CONV_CALLS[:-1]),
    *(SpecCall(_SPEC, Op.CONV2D_BACKWARD_WEIGHT, c.spec) for c in CONV_CALLS[:-1]),
    *(SpecCall(_SPEC, Op.MAX_POOL_BACKWARD, spec) for spec in _POOLS),
    SpecCall(_SPEC, Op.BATCH_NORM_STATS, _STATS),
    SpecCall(_SPEC, Op.BATCH_NORM_BACKWARD_REDUCE, _STATS),
    SpecCall(_SPEC, Op.CHANNEL_AFFINE, _STATS),
    SpecCall(_SPEC, Op.PLANE_BROADCAST, _STATS, 1.0 / 30),
    SpecCall(_SPEC, Op.BATCH_NORM_STATS, AmdConvSpec(1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0)),
]
SPEC_CALLS = [*MATMUL_CALLS, *CONV_CALLS, *POOL_CALLS, *NORM_CALLS, *OPERATION_CALLS]


def _call_id(call: SpecCall) -> str:
    return f"{call.method[8:]} {call.operation.name} {call.spec}"


@pytest.mark.parametrize("call", SPEC_CALLS, ids=[_call_id(c) for c in SPEC_CALLS])
def test_each_spec_family_queues_the_amd_bytes_for_its_spec(
    card: Card, gpu: NvMemoryContext, call: SpecCall
) -> None:
    a, b, out = (gpu.allocate(PAGE) for _ in range(3))
    card.sent.clear()
    call(gpu, a, b, out)
    count = call.count
    threads = -(-count // 64) * 64
    assert card.sent == [
        ("bound", "elementwise"),
        (
            "enqueue",
            _elementwise_kernel(call.operation, call.spec),
            _args(a, a if call.unary else b, out, count, call.alpha),
            (threads // 64, 1, 1),
            (64, 1, 1),
        ),
    ]
    assert card.queued == 1
    call(gpu, a, b, out)  # the same spec: the same kernel, nothing built
    assert [s[0] for s in card.sent].count("bound") == 1


def test_a_kernel_is_built_per_operation_and_shape_and_a_repeat_builds_none(
    card: Card, gpu: NvMemoryContext
) -> None:
    a, b, out = (gpu.allocate(PAGE) for _ in range(3))
    first, other = AmdMatmulSpec(2, 3, 4, 3, 1, 4, 1), AmdMatmulSpec(4, 3, 2, 3, 1, 2, 1)
    card.sent.clear()
    for spec in (first, first, other, first, other):
        gpu.run_amd_matmul(a, b, out, spec)
    gpu.run_amd_row_add(a, b, out, first)  # another operation, the same shape
    kernels = [s[1] for s in card.sent if s[0] == "enqueue"]
    assert [s[0] for s in card.sent].count("bound") == 3
    assert kernels[0] == kernels[1] == kernels[3] != kernels[2] == kernels[4] != kernels[5]


@pytest.mark.parametrize("call", SPEC_CALLS[:1] + SPEC_CALLS[3:5], ids=["matmul", "row add", "sum"])
def test_a_spec_family_with_a_zero_dimension_is_refused_as_the_amd_path_refuses_it(
    card: Card, gpu: NvMemoryContext, call: SpecCall
) -> None:
    va = gpu.allocate(PAGE)
    before = len(card.sent)
    empty = SpecCall(call.method, call.operation, AmdMatmulSpec(0, 3, 4, 3, 1, 4, 1), call.alpha)
    with pytest.raises(ValueError, match=r".") as amd:
        empty.spec.validate()  # MemoryContext validates the spec first
    with pytest.raises(ValueError, match=r".") as nv:
        empty(gpu, va, va + 1024, va + 2048)
    assert str(nv.value) == str(amd.value)
    assert card.sent[before:] == []


def test_a_spec_family_reaching_past_a_live_allocation_is_refused_with_nothing_sent(
    card: Card, gpu: NvMemoryContext
) -> None:
    spec = AmdMatmulSpec(16, 16, 16, 16, 1, 16, 1)
    small, big, out = gpu.allocate(255 * 4), gpu.allocate(PAGE), gpu.allocate(PAGE)
    before = len(card.sent)
    for call in (
        lambda: gpu.run_amd_matmul(small, big, out, spec),  # a: 256 floats
        lambda: gpu.run_amd_matmul(big, small, out, spec),  # b
        lambda: gpu.run_amd_row_add(big, big, small, spec),  # the output
    ):
        with pytest.raises(MemoryAccessBoundsError):
            call()
    assert card.sent[before:] == []


def test_column_sum_is_refused_when_its_columns_reach_past_what_the_amd_validator_checks(
    card: Card, gpu: NvMemoryContext
) -> None:
    # The kernel adds n columns (a_stride1 apart) of m rows; the AMD validator sizes input a by
    # k instead of n. With k < n it would let the kernel read past the allocation: here the
    # span the kernel reads is checked too.
    spec = AmdMatmulSpec(4, 1, 8, 8, 1, 1, 1)
    a, out = gpu.allocate(25 * 4), gpu.allocate(8 * 4)
    operands = amd_vector._elementwise_operands(Op.COLUMN_SUM, a, None, out, 8, spec)
    assert operands.input_a_count == 25  # (4 - 1) * 8 + 1: not the 32 the kernel reads
    before = len(card.sent)
    with pytest.raises(MemoryAccessBoundsError):
        gpu.run_amd_column_sum(a, out, spec)
    assert card.sent[before:] == []
    wide = gpu.allocate(32 * 4)
    gpu.run_amd_column_sum(wide, out, spec)
    assert card.queued == 1


@pytest.mark.skipif(not _image_built(), reason=f"build the compiler image: {BUILD_COMMAND}")
@pytest.mark.parametrize("call", SPEC_CALLS, ids=[_call_id(c) for c in SPEC_CALLS])
def test_each_spec_kernel_compiles_with_amds_layout_and_block(call: SpecCall) -> None:
    assert problems(ELEMENTWISE, _elementwise_kernel(call.operation, call.spec)) == []


def _spec_inputs(call: SpecCall, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return inputs a and b for ``call``, on the FP32 grid."""
    a_count, b_count = elementwise_reference.input_counts(call.operation, call.spec, call.count)
    a = _grid_values(a_count, seed)
    b = _grid_values(b_count or 1, seed + 1)
    if call.operation is Op.BATCH_NORM:  # [weight | bias | mean | variance]: a positive variance
        b.view(4, -1)[3].abs_().add_(0.25)
    if call.operation is Op.MAX_POOL_BACKWARD:  # b: the int64 indices max pooling chose
        spec = call.spec
        assert isinstance(spec, AmdConvSpec)
        x = _grid_values(spec.input_element_count, seed + 2).view(
            spec.batch, spec.in_channels, spec.input_height, spec.input_width
        )
        kernel = (spec.kernel_height, spec.kernel_width)
        stride, padding = (spec.stride_height, spec.stride_width), (spec.pad_height, spec.pad_width)
        _y, chosen = torch.nn.functional.max_pool2d(x, kernel, stride, padding, return_indices=True)
        b = chosen.flatten().view(torch.float32)
    return a, b


def _run_on(gpu: NvMemoryContext, call: SpecCall, a: torch.Tensor, b: torch.Tensor) -> Any:  # noqa: ANN401
    """Run ``call`` on ``a`` and ``b``; return what it wrote and what CPU PyTorch says."""
    out_count = call.count
    a_va, b_va = _put(gpu, a), _put(gpu, b)
    out = _put(gpu, torch.full((out_count,), 3.0))
    call(gpu, a_va, b_va, out)
    got = _get(gpu, out, out_count)  # the read flushes
    want = elementwise_reference.expected(
        call.operation, call.spec, call.alpha, a, b, torch.full((out_count,), 3.0)
    )
    indices = None
    if want.indices is not None:
        indices = _get(gpu, b_va, out_count, torch.int64)
    return got, want, indices


def _stand_in_checks(
    stand_in: tuple[NvMemoryContext, Any],
    calls: list[SpecCall],
    *,
    close: bool = True,
) -> None:
    gpu, model = stand_in
    launched = _on_stand_in(model, list(dict.fromkeys((c.operation, c.spec) for c in calls)))
    for seed, call in enumerate(calls):
        a, b = _spec_inputs(call, 10 * seed)
        got, want, indices = _run_on(gpu, call, a, b)
        assert torch.equal(got, want.values), call
        if want.indices is not None:
            assert torch.equal(indices, want.indices), call
    assert launched == [c.operation for c in calls]
    if close:
        gpu.close()


def test_on_the_stand_in_matmul_row_add_and_column_sum_write_cpu_pytorchs_answer(
    stand_in: tuple[NvMemoryContext, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each distinct shape is one compile (nvcc or the disk cache) on a real NvContext; a repeat
    # of a shape is none, and the second calls run what the first compiled.
    from chestnut_runtime import nv_launch  # noqa: PLC0415 - loads TinyGrad

    compiles: list[str] = []
    real = nv_launch.compile_kernel
    monkeypatch.setattr(nv_launch, "compile_kernel", lambda k: compiles.append(k.name) or real(k))
    _stand_in_checks(stand_in, [*MATMUL_CALLS, *MATMUL_CALLS], close=False)
    assert compiles == ["elementwise"] * len(MATMUL_CALLS)
    stand_in[0].close()


def test_a_convolution_with_no_output_is_refused_as_the_amd_path_refuses_it(
    card: Card, gpu: NvMemoryContext
) -> None:
    va = gpu.allocate(PAGE)
    before = len(card.sent)
    for spec in (
        AmdConvSpec(0, 2, 3, 5, 5, 3, 3, 1, 1, 1, 1),  # no batch
        AmdConvSpec(1, 1, 1, 2, 2, 3, 3, 1, 1, 0, 0),  # the kernel exceeds the padded input
        AmdConvSpec(1, 1, 1, 4, 4, 3, 3, 0, 1, 0, 0),  # a zero stride
    ):
        with pytest.raises(ValueError, match=r".") as amd:
            spec.validate()
        with pytest.raises(ValueError, match=r".") as nv:
            gpu.run_amd_conv2d(va, va + 1024, va + 2048, spec)
        assert str(nv.value) == str(amd.value)
    assert card.sent[before:] == []


def test_on_the_stand_in_conv2d_writes_cpu_pytorchs_answer(
    stand_in: tuple[NvMemoryContext, Any],
) -> None:
    _stand_in_checks(stand_in, CONV_CALLS)


def test_on_the_stand_in_each_pooling_writes_cpu_pytorchs_answer(
    stand_in: tuple[NvMemoryContext, Any],
) -> None:
    # Max pooling: F.max_pool2d's values and indices (the first largest in each window, with
    # ties everywhere on the grid). Average pooling: the kernel's global mean of each plane at
    # every output position (elementwise_reference says why), which is F.adaptive_avg_pool2d's
    # for the last spec, whose kernel covers the input.
    _stand_in_checks(stand_in, POOL_CALLS)
    last = AmdConvSpec(2, 3, 3, 5, 4, 5, 4, 1, 1, 0, 0)
    assert POOL_CALLS[-1].spec == last
    x = _grid_values(last.input_element_count, 7)
    pooled = (
        torch.nn.functional.adaptive_avg_pool2d(x.view(2, 3, 5, 4).double(), 1).float().flatten()
    )
    want = elementwise_reference.expected(Op.AVG_POOL, last, 1.0, x, x[:0], pooled).values
    assert torch.equal(want, pooled)


@pytest.mark.parametrize("epsilon", [0.0, -1e-5, math.inf, math.nan], ids=str)
def test_batch_norm_refuses_what_memory_context_refuses_in_its_words(
    card: Card, gpu: NvMemoryContext, epsilon: float
) -> None:
    va = gpu.allocate(PAGE)
    before = len(card.sent)
    message = f"batch-norm epsilon must be finite and positive, got {epsilon!r}"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        gpu.run_amd_batch_norm(va, va + 1024, va + 2048, _NORM, epsilon)
    assert card.sent[before:] == []


def test_on_the_stand_in_batch_norm_writes_cpu_pytorchs_answer(
    stand_in: tuple[NvMemoryContext, Any],
) -> None:
    _stand_in_checks(stand_in, NORM_CALLS)


def test_spec_operation_refusals_are_the_amd_paths_in_its_words_with_nothing_sent(
    card: Card, gpu: NvMemoryContext
) -> None:
    va = gpu.allocate(PAGE)
    before = len(card.sent)
    conv, matmul = AmdConvSpec(1, 1, 1, 4, 4, 3, 3, 1, 1, 0, 0), AmdMatmulSpec(2, 2, 2, 2, 1, 2, 1)
    for operation, spec in (
        (Op.ADD, matmul),  # no spec of its own: ValueError
        (UNIFORM, conv),  # nor here: its spec is the generator's
        (Op.MATMUL, conv),  # the wrong spec: TypeError
        (Op.CHANNEL_AFFINE, matmul),
        (Op.CONV2D_BACKWARD_INPUT, AmdConvSpec(1, 1, 1, 2, 2, 3, 3, 1, 1, 0, 0)),  # no output
    ):
        with pytest.raises((ValueError, TypeError)) as amd:
            amd_vector._implied_element_count(operation, spec)
        with pytest.raises((ValueError, TypeError)) as nv:
            gpu.run_amd_spec_operation(operation, va, va + 1024, va + 2048, spec)
        assert (type(nv.value), str(nv.value)) == (type(amd.value), str(amd.value)), operation
    with pytest.raises(ValueError, match="input_b_va must be None"):  # a unary one given a b
        gpu.run_amd_spec_operation(Op.BATCH_NORM_STATS, va, va + 1024, va + 2048, _STATS)
    assert card.sent[before:] == []


def test_a_spec_operation_and_its_own_method_share_one_kernel(
    card: Card, gpu: NvMemoryContext
) -> None:
    a, b, out = (gpu.allocate(PAGE) for _ in range(3))
    spec = AmdMatmulSpec(2, 3, 4, 3, 1, 4, 1)
    card.sent.clear()
    gpu.run_amd_matmul(a, b, out, spec)
    gpu.run_amd_spec_operation(Op.MATMUL, a, b, out, spec)
    launches = [s for s in card.sent if s[0] == "enqueue"]
    assert [s[0] for s in card.sent].count("bound") == 1
    assert launches[0][1:] == launches[1][1:]


def test_on_the_stand_in_each_spec_operation_writes_cpu_pytorchs_answer(
    stand_in: tuple[NvMemoryContext, Any],
) -> None:
    _stand_in_checks(stand_in, OPERATION_CALLS)


def test_after_a_failed_flush_each_spec_family_is_refused_with_nothing_sent(
    card: Card, gpu: NvMemoryContext
) -> None:
    a, b, out = (gpu.allocate(PAGE) for _ in range(3))
    card.broken = "a flush that did not finish"
    before = len(card.sent)
    for call in SPEC_CALLS[::4]:
        with pytest.raises(NvLaunchError, match="reset the card"):
            call(gpu, a, b, out)
    with pytest.raises(NvLaunchError, match="reset the card"):
        gpu.run_amd_elementwise(Op.RELU, a, None, out, 8)
    assert card.sent[before:] == []


@pytest.mark.parametrize("state", ["closed", "a failed flush"])
def test_batch_norm_on_a_closed_or_broken_context_refuses_that_before_a_bad_epsilon(
    card: Card, gpu: NvMemoryContext, state: str
) -> None:
    # As every other method: the context's state is heard first, whatever the arguments.
    va = gpu.allocate(PAGE)
    if state == "closed":
        gpu.close()
        error, words = NvContextError, "the NVIDIA context is closed"
    else:
        card.broken = "a flush that did not finish"
        error, words = NvLaunchError, "reset the card"
    before = len(card.sent)
    with pytest.raises(error, match=words):
        gpu.run_amd_batch_norm(va, va + 1024, va + 2048, _NORM, -1.0)
    assert card.sent[before:] == []


# These kernels read input channel c for output channel c (batch norm also input position p
# for output position p), and amd_vector does not check what a spec says about it. Each
# direction, from the kernel text: the specs whose kernel reads past a span the validator sized
# are refused; MAX_POOL_BACKWARD with fewer input than output channels is refused too, as
# semantic (with more than one image the kernel takes one image's gradient for another's); the
# rest read nothing out of span and run.
READS_PAST = [
    (Op.MAX_POOL, AmdConvSpec(2, 2, 3, 4, 4, 2, 2, 2, 2, 0, 0), "reads past"),
    (Op.AVG_POOL, AmdConvSpec(2, 2, 3, 4, 4, 2, 2, 2, 2, 0, 0), "reads past"),
    (Op.MAX_POOL_WITH_INDICES, AmdConvSpec(2, 2, 3, 4, 4, 2, 2, 2, 2, 0, 0), "reads past"),
    (Op.MAX_POOL_BACKWARD, AmdConvSpec(2, 3, 2, 4, 4, 2, 2, 2, 2, 0, 0), "reads past"),
    (Op.MAX_POOL_BACKWARD, AmdConvSpec(2, 2, 3, 4, 4, 2, 2, 2, 2, 0, 0), "semantic"),
    (Op.BATCH_NORM, AmdConvSpec(2, 2, 3, 4, 4, 1, 1, 1, 1, 0, 0), "reads past"),
    (Op.BATCH_NORM, AmdConvSpec(2, 2, 2, 4, 4, 1, 1, 1, 1, 1, 1), "outside its input plane"),
    (Op.BATCH_NORM, AmdConvSpec(2, 2, 2, 4, 4, 1, 1, 1, 1, 1, 0), "outside its input plane"),
]
HARMLESS = [
    SpecCall("run_amd_max_pool", Op.MAX_POOL, AmdConvSpec(2, 3, 2, 4, 5, 2, 2, 2, 2, 0, 0)),
    SpecCall("run_amd_avg_pool", Op.AVG_POOL, AmdConvSpec(2, 3, 2, 4, 5, 4, 5, 1, 1, 0, 0)),
    SpecCall(
        "run_amd_max_pool_with_indices",
        Op.MAX_POOL_WITH_INDICES,
        AmdConvSpec(2, 3, 2, 4, 5, 2, 2, 2, 2, 0, 0),
    ),
    SpecCall(
        "run_amd_batch_norm", Op.BATCH_NORM, AmdConvSpec(2, 3, 2, 4, 5, 1, 1, 1, 1, 0, 0), 1e-5
    ),
    SpecCall(
        "run_amd_batch_norm", Op.BATCH_NORM, AmdConvSpec(2, 3, 3, 4, 5, 1, 1, 2, 2, 0, 0), 1e-5
    ),
]


@pytest.mark.parametrize(
    ("operation", "spec", "why"), READS_PAST, ids=[f"{o.name} {w}" for o, _s, w in READS_PAST]
)
def test_a_spec_whose_kernel_would_read_outside_the_checked_spans_is_refused(
    card: Card,
    gpu: NvMemoryContext,
    operation: AmdElementwiseOperation,
    spec: AmdConvSpec,
    why: str,
) -> None:
    # MemoryContext would launch these (the AMD validator takes them); here they are refused,
    # naming why, with nothing sent.
    a, b, out = (gpu.allocate(PAGE) for _ in range(3))
    unary = amd_vector._OPERATIONS[operation].unary
    count = amd_vector._implied_element_count(operation, spec)
    amd_vector._elementwise_operands(operation, a, None if unary else b, out, count, conv_spec=spec)
    before = len(card.sent)
    with pytest.raises(ValueError, match=why):
        gpu.run_amd_spec_operation(operation, a, None if unary else b, out, spec)
    assert card.sent[before:] == []


@pytest.mark.parametrize("call", HARMLESS, ids=_call_id)
def test_the_harmless_direction_of_each_refused_spec_runs(
    card: Card, gpu: NvMemoryContext, call: SpecCall
) -> None:
    a, b, out = (gpu.allocate(PAGE) for _ in range(3))
    card.sent.clear()
    call(gpu, a, b, out)
    assert card.queued == 1


def test_on_the_stand_in_the_harmless_directions_write_the_references_answer(
    stand_in: tuple[NvMemoryContext, Any],
) -> None:
    # Fewer output than input channels: the first channels, pooled or normalised; a smaller
    # batch-norm output plane: its top-left corner (elementwise_reference says so).
    _stand_in_checks(stand_in, HARMLESS)
