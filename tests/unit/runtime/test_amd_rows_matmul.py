import struct
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
import torch

from chestnut_runtime import (
    ROWS_MATMUL_BLOCK_SOURCE,
    ROWS_MATMUL_LOCAL_THREADS,
    ROWS_MATMUL_MAX_M,
    ROWS_MATMUL_MIN_M,
    ROWS_MATMUL_TILE_N,
    AmdElementwiseDType,
    AmdKernelImage,
    AmdRowsMatmulSpec,
    lint_hip_kernel,
    rows_matmul_kernel,
    rows_matmul_kernel_source,
    validate_rows_matmul_spec,
)
from chestnut_runtime.amd_persistent_vector import AMD_PERSISTENT_VECTOR_IMAGE_SLOT_SIZE
from chestnut_runtime.amd_rows_matmul import (
    ROWS_MATMUL_KERNARG_SIZE,
    ROWS_MATMUL_LDS_BYTES,
    ROWS_MATMUL_MAX_K,
    rows_matmul_kernargs,
    rows_matmul_launch,
)
from chestnut_runtime.amd_stream import AMD_STREAM_KERNARG_SLOT_SIZE
from chestnut_runtime.amd_vm import VIRTUAL_ADDRESS_BASE
from tests.fakes.memory_context import FakeMemoryContext

if TYPE_CHECKING:
    from collections.abc import Sequence

BF16 = AmdElementwiseDType.BF16
FP16 = AmdElementwiseDType.FP16
FP32 = AmdElementwiseDType.FP32
_BASE = VIRTUAL_ADDRESS_BASE + (1 << 24)
_MIB = 1 << 20
_U32_MAX = 0xFFFFFFFF
_TORCH = {BF16: torch.bfloat16, FP16: torch.float16, FP32: torch.float32}


def _spec(  # noqa: PLR0913 - one product's sizes and buffers
    m: int = 3,
    n: int = 5,
    k: int = 24,
    *,
    dtype: AmdElementwiseDType = BF16,
    x_va: int = _BASE,
    w_va: int = _BASE + _MIB,
    y_va: int = _BASE + 2 * _MIB,
    out_dtype: AmdElementwiseDType | None = None,
) -> AmdRowsMatmulSpec:
    return AmdRowsMatmulSpec(dtype, m, n, k, x_va, w_va, y_va, out_dtype)


@pytest.mark.parametrize("dtype", [BF16, FP16], ids=str)
@pytest.mark.parametrize("out", [None, "same", FP32], ids=str)
def test_rows_matmul_validation_accepts_the_contract(
    dtype: AmdElementwiseDType, out: AmdElementwiseDType | str | None
) -> None:
    out_dtype = dtype if out == "same" else out
    assert out_dtype is None or isinstance(out_dtype, AmdElementwiseDType)
    out_size = 4 if out_dtype is FP32 else 2
    w_va, y_va = _BASE + (1 << 32), _BASE + (2 << 32)  # past the largest operands below
    for m, n, k in ((2, 1, 1), (15, 7, 9), (16, 151936, 2048), (17, 2048, 6144), (32, 6144, 2048)):
        spec = _spec(m, n, k, dtype=dtype, w_va=w_va, y_va=y_va, out_dtype=out_dtype)
        assert validate_rows_matmul_spec(spec) == (
            (_BASE, m * k * 2),
            (w_va, n * k * 2),
            (y_va, m * n * out_size),
        )
    # The inputs may alias: only the output must stand apart.
    validate_rows_matmul_spec(_spec(2, 4, 8, dtype=dtype, w_va=_BASE, out_dtype=out_dtype))


def test_rows_matmul_validation_rejects_each_violation_with_its_limit() -> None:
    with pytest.raises(ValueError, match="BF16 or FP16"):
        validate_rows_matmul_spec(_spec(dtype=FP32))
    with pytest.raises(ValueError, match="BF16 or FP16"):
        validate_rows_matmul_spec(replace(_spec(), dtype="bf16"))
    with pytest.raises(ValueError, match="output dtype must be BF16 or FP32"):
        validate_rows_matmul_spec(_spec(out_dtype=FP16))
    limits = f"m must be in \\[{ROWS_MATMUL_MIN_M}, {ROWS_MATMUL_MAX_M}\\]"
    for m in (0, 1, ROWS_MATMUL_MAX_M + 1, True):
        with pytest.raises(ValueError, match=limits):
            validate_rows_matmul_spec(replace(_spec(), m=m))
    for n in (0, _U32_MAX + 1, True):
        with pytest.raises(ValueError, match="n must be a positive"):
            validate_rows_matmul_spec(replace(_spec(), n=n))
    for k in (0, ROWS_MATMUL_MAX_K + 1, True):
        with pytest.raises(ValueError, match=f"k must be in \\[1, {ROWS_MATMUL_MAX_K}\\]"):
            validate_rows_matmul_spec(replace(_spec(), k=k))
    with pytest.raises(ValueError, match="work groups"):
        validate_rows_matmul_spec(_spec(n=_U32_MAX, k=1, w_va=_BASE + (1 << 40)))
    with pytest.raises(ValueError, match="aligned to 2"):
        validate_rows_matmul_spec(_spec(x_va=_BASE + 1))
    with pytest.raises(ValueError, match="aligned to 2"):
        validate_rows_matmul_spec(_spec(w_va=_BASE + _MIB + 1))
    with pytest.raises(ValueError, match="aligned to 4"):
        validate_rows_matmul_spec(_spec(y_va=_BASE + 2 * _MIB + 2, out_dtype=FP32))
    with pytest.raises(ValueError, match="virtual address"):
        validate_rows_matmul_spec(_spec(y_va=0))
    with pytest.raises(ValueError, match="output overlaps input x"):
        validate_rows_matmul_spec(_spec(m=3, k=24, y_va=_BASE + 3 * 24 * 2 - 2))
    with pytest.raises(ValueError, match="output overlaps input w"):
        validate_rows_matmul_spec(_spec(m=3, n=5, y_va=_BASE + _MIB - 4))
    # Touching but not overlapping is fine on both sides.
    validate_rows_matmul_spec(_spec(m=3, k=24, y_va=_BASE + 3 * 24 * 2))
    validate_rows_matmul_spec(_spec(m=3, n=5, y_va=_BASE + _MIB - 3 * 5 * 2))


def _fake_kernel(kernarg_segment_size: int = 256) -> AmdKernelImage:
    return AmdKernelImage(b"\0" * 256, 0, 0, 0, 0, 0, True, 0, 0, kernarg_segment_size, 0, 0)


def test_rows_matmul_kernargs_pack_buffers_and_sizes() -> None:
    spec = _spec(m=17, n=2048, k=6144)
    packed = rows_matmul_kernargs(_fake_kernel(), spec)
    assert ROWS_MATMUL_KERNARG_SIZE == 40
    expected = struct.pack("<3Q4I", _BASE, _BASE + _MIB, _BASE + 2 * _MIB, 17, 2048, 6144, 0)
    assert packed == expected.ljust(256, b"\0")
    with pytest.raises(ValueError, match="kernarg"):
        rows_matmul_kernargs(_fake_kernel(32), spec)


@pytest.mark.parametrize(
    ("n", "groups"),
    [
        (1, 1),
        (ROWS_MATMUL_TILE_N - 1, 1),
        (ROWS_MATMUL_TILE_N, 1),
        (ROWS_MATMUL_TILE_N + 1, 2),
        (2048, 2048 // ROWS_MATMUL_TILE_N),
        (151936, 151936 // ROWS_MATMUL_TILE_N),
    ],
)
@pytest.mark.parametrize("m", [ROWS_MATMUL_MIN_M, 16, 17, ROWS_MATMUL_MAX_M])
def test_rows_matmul_launch_gives_every_16_weight_rows_one_group(
    n: int, groups: int, m: int
) -> None:
    global_threads, local_threads = rows_matmul_launch(_spec(m=m, n=n))
    assert local_threads == ROWS_MATMUL_LOCAL_THREADS
    assert local_threads % 32 == 0
    assert global_threads == groups * ROWS_MATMUL_LOCAL_THREADS


def test_rows_matmul_source_is_the_block_plus_an_entry_point() -> None:
    for dtype in (BF16, FP16):
        for out_dtype in (None, FP32):
            source = rows_matmul_kernel_source(dtype, out_dtype)
            assert ROWS_MATMUL_BLOCK_SOURCE in source
            assert 'extern "C"' not in ROWS_MATMUL_BLOCK_SOURCE
            assert source.count('extern "C"') == 1
    for name in (
        "rows_wave_partial",
        "rows_store_partial",
        "rows_group_sum",
        "rows_element_m",
        "rows_element_n",
        "ROWS_WAVES",
    ):
        assert name in ROWS_MATMUL_BLOCK_SOURCE
    with pytest.raises(ValueError, match="BF16 or FP16"):
        rows_matmul_kernel_source(FP32)
    with pytest.raises(ValueError, match="output dtype"):
        rows_matmul_kernel_source(BF16, FP16)


@pytest.fixture(scope="module")
def _comgr() -> None:
    try:
        rows_matmul_kernel(BF16)
    except Exception as error:  # noqa: BLE001 - any loader or device-library failure skips
        pytest.skip(f"COMGR cannot compile gfx1200 kernels here: {error}")


@pytest.mark.usefixtures("_comgr")
@pytest.mark.parametrize("dtype", [BF16, FP16], ids=str)
@pytest.mark.parametrize("out_fp32", [False, True], ids=["same", "fp32"])
def test_rows_matmul_kernels_lint_clean_and_fit_a_slot(
    dtype: AmdElementwiseDType, out_fp32: bool
) -> None:
    out_dtype = FP32 if out_fp32 else None
    report = lint_hip_kernel(
        rows_matmul_kernel_source(dtype, out_dtype), max_lds_bytes=ROWS_MATMUL_LDS_BYTES
    )
    assert report.kernel_name == "rows_matmul"
    assert report.vgpr_spill_count == report.sgpr_spill_count == 0
    assert report.private_segment_bytes == 0
    assert report.lds_bytes == ROWS_MATMUL_LDS_BYTES
    assert ROWS_MATMUL_KERNARG_SIZE <= report.kernarg_bytes <= AMD_STREAM_KERNARG_SLOT_SIZE
    kernel = rows_matmul_kernel(dtype, out_dtype=out_dtype)
    assert kernel.wave32
    assert kernel.enable_dispatch_ptr == 0
    assert kernel.group_segment_size == ROWS_MATMUL_LDS_BYTES
    assert len(kernel.image) <= AMD_PERSISTENT_VECTOR_IMAGE_SLOT_SIZE
    assert rows_matmul_kernel(dtype, out_dtype=out_dtype) is kernel  # cached, never per shape
    if not out_fp32:
        assert rows_matmul_kernel(dtype, out_dtype=dtype) is kernel


@pytest.mark.usefixtures("_comgr")
def test_a_kernel_calling_none_of_the_block_helpers_compiles_strictly() -> None:
    # A kernel may use the block for its types and macros alone; strict compilation must not
    # reject the helpers it leaves uncalled (-Wunused-function under -Werror).
    entry = r"""
extern "C" __attribute__((global, amdgpu_flat_work_group_size(ROWS_THREADS, ROWS_THREADS)))
void copy_rows(unsigned long long x, unsigned long long y) {
  const rows_u32 i = __builtin_amdgcn_workitem_id_x();
  ((ROWS_GLOBAL float*)y)[i] = ((const ROWS_GLOBAL float*)x)[i];
}
"""
    report = lint_hip_kernel("#define ROWS_BF16 1\n" + ROWS_MATMUL_BLOCK_SOURCE + entry)
    assert report.kernel_name == "copy_rows"
    assert report.lds_bytes == 0


def _run_fake(
    context: FakeMemoryContext,
    dtype: AmdElementwiseDType,
    x: "Sequence[Sequence[float]]",
    weights: "Sequence[Sequence[float]]",
    out_dtype: AmdElementwiseDType | None,
) -> torch.Tensor:
    m, k, n = len(x), len(x[0]), len(weights)
    out = out_dtype or dtype
    x_va, w_va = context.allocate(m * k * 2), context.allocate(n * k * 2)
    y_va = context.allocate(m * n * out.element_size)
    context.write_va(x_va, torch.tensor(x, dtype=_TORCH[dtype]).view(torch.uint8).numpy())
    context.write_va(w_va, torch.tensor(weights, dtype=_TORCH[dtype]).view(torch.uint8).numpy())
    context.run_amd_rows_matmul(dtype, (m, n, k), x_va, w_va, y_va, out_dtype=out_dtype)
    (call,) = context.rows_matmul_calls
    assert call == AmdRowsMatmulSpec(dtype, m, n, k, x_va, w_va, y_va, out_dtype)
    raw = bytearray(context.read_va(y_va, m * n * out.element_size))
    return torch.frombuffer(raw, dtype=_TORCH[out]).reshape(m, n)


@pytest.mark.parametrize("dtype", [BF16, FP16], ids=str)
@pytest.mark.parametrize("out_fp32", [False, True], ids=["same", "fp32"])
def test_fake_rows_matmul_matches_a_pure_python_reference(
    dtype: AmdElementwiseDType, out_fp32: bool
) -> None:
    # Small integers: every product and partial sum is exact in FP32 and in the output dtype,
    # so a plain Python integer sum is the reference whatever order the model adds in.
    m, n, k = 17, 37, 19
    weights = [[(3 * row + 5 * col) % 7 - 3 for col in range(k)] for row in range(n)]
    x = [[(col + 2 * row) % 5 - 2 for col in range(k)] for row in range(m)]
    expected = [
        [sum(a * b for a, b in zip(x_row, w_row, strict=True)) for w_row in weights] for x_row in x
    ]
    actual = _run_fake(FakeMemoryContext(), dtype, x, weights, FP32 if out_fp32 else None)
    assert actual.tolist() == expected


def test_fake_rows_matmul_rounds_once_from_fp32() -> None:
    # 256 + 1 is a BF16 tie (rounds to 256); summing in BF16 element by element would also
    # land on 256, so the first output separates one final rounding from per-step rounding.
    weights = [[256.0, 1.0, 1.0, 0.0], [256.0, 1.0, 0.0, 0.0]]
    x = [[1.0] * 4, [1.0] * 4]
    actual = _run_fake(FakeMemoryContext(), BF16, x, weights, None)
    # 256 + 1 + 1 rounded per step would give 256.
    assert actual.tolist() == [[258.0, 256.0], [258.0, 256.0]]


def test_fake_rows_matmul_validates_with_the_runtime_validator() -> None:
    context = FakeMemoryContext()
    x_va, w_va, y_va = context.allocate(64), context.allocate(64), context.allocate(64)
    with pytest.raises(ValueError, match="m must be in"):
        context.run_amd_rows_matmul(BF16, (1, 2, 4), x_va, w_va, y_va)
    with pytest.raises(ValueError, match="output overlaps input x"):
        context.run_amd_rows_matmul(BF16, (2, 2, 4), x_va, w_va, x_va)
    assert context.rows_matmul_calls == []
