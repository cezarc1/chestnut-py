import struct
from dataclasses import replace

import pytest
import torch

from chestnut_runtime import (
    GEMV_BLOCK_SOURCE,
    GEMV_LOCAL_THREADS,
    GEMV_MAX_K,
    GEMV_ROWS_PER_GROUP,
    AmdElementwiseDType,
    AmdGemvSpec,
    AmdKernelImage,
    gemv_kernel,
    gemv_kernel_source,
    lint_hip_kernel,
    validate_gemv_spec,
)
from chestnut_runtime.amd_gemv import (
    GEMV_KERNARG_SIZE,
    GEMV_LDS_BYTES,
    gemv_kernargs,
    gemv_launch,
)
from chestnut_runtime.amd_persistent_vector import AMD_PERSISTENT_VECTOR_IMAGE_SLOT_SIZE
from chestnut_runtime.amd_stream import AMD_STREAM_KERNARG_SLOT_SIZE
from chestnut_runtime.amd_vm import VIRTUAL_ADDRESS_BASE
from tests.fakes.memory_context import FakeMemoryContext

BF16 = AmdElementwiseDType.BF16
FP16 = AmdElementwiseDType.FP16
FP32 = AmdElementwiseDType.FP32
_BASE = VIRTUAL_ADDRESS_BASE + (1 << 24)
_MIB = 1 << 20
_U32_MAX = 0xFFFFFFFF
_TORCH = {BF16: torch.bfloat16, FP16: torch.float16, FP32: torch.float32}


def _spec(  # noqa: PLR0913 - one product's sizes and buffers
    n: int = 5,
    k: int = 24,
    *,
    dtype: AmdElementwiseDType = BF16,
    w_va: int = _BASE,
    x_va: int = _BASE + _MIB,
    y_va: int = _BASE + 2 * _MIB,
    out_dtype: AmdElementwiseDType | None = None,
) -> AmdGemvSpec:
    return AmdGemvSpec(dtype, n, k, w_va, x_va, y_va, out_dtype)


@pytest.mark.parametrize("dtype", [BF16, FP16], ids=str)
@pytest.mark.parametrize("out", [None, "same", FP32], ids=str)
def test_gemv_validation_accepts_the_contract(
    dtype: AmdElementwiseDType, out: AmdElementwiseDType | str | None
) -> None:
    out_dtype = dtype if out == "same" else out
    assert out_dtype is None or isinstance(out_dtype, AmdElementwiseDType)
    out_size = 4 if out_dtype is FP32 else 2
    x_va, y_va = _BASE + (1 << 32), _BASE + (2 << 32)  # past the largest weights below
    for n, k in ((1, 1), (7, 9), (151936, 2048), (2048, GEMV_MAX_K)):
        spec = _spec(n, k, dtype=dtype, x_va=x_va, y_va=y_va, out_dtype=out_dtype)
        assert validate_gemv_spec(spec) == ((_BASE, n * k * 2), (x_va, k * 2), (y_va, n * out_size))
    # The inputs may alias: only the output must stand apart.
    validate_gemv_spec(_spec(4, 8, dtype=dtype, x_va=_BASE, out_dtype=out_dtype))


def test_gemv_validation_rejects_each_violation_with_its_limit() -> None:
    with pytest.raises(ValueError, match="BF16 or FP16"):
        validate_gemv_spec(_spec(dtype=FP32))
    with pytest.raises(ValueError, match="BF16 or FP16"):
        validate_gemv_spec(replace(_spec(), dtype="bf16"))
    with pytest.raises(ValueError, match="output dtype must be BF16 or FP32"):
        validate_gemv_spec(_spec(out_dtype=FP16))
    with pytest.raises(ValueError, match="n must be a positive"):
        validate_gemv_spec(_spec(n=0))
    with pytest.raises(ValueError, match="n must be a positive"):
        validate_gemv_spec(_spec(n=_U32_MAX + 1))
    with pytest.raises(ValueError, match="n must be a positive"):
        validate_gemv_spec(replace(_spec(), n=True))
    with pytest.raises(ValueError, match=f"k must be in \\[1, GEMV_MAX_K={GEMV_MAX_K}\\]"):
        validate_gemv_spec(_spec(k=0))
    with pytest.raises(ValueError, match=f"k must be in \\[1, GEMV_MAX_K={GEMV_MAX_K}\\]"):
        validate_gemv_spec(_spec(k=GEMV_MAX_K + 1))
    with pytest.raises(ValueError, match="work groups"):
        validate_gemv_spec(_spec(n=_U32_MAX, k=1))
    with pytest.raises(ValueError, match="aligned to 2"):
        validate_gemv_spec(_spec(w_va=_BASE + 1))
    with pytest.raises(ValueError, match="aligned to 2"):
        validate_gemv_spec(_spec(x_va=_BASE + _MIB + 1))
    with pytest.raises(ValueError, match="aligned to 4"):
        validate_gemv_spec(_spec(y_va=_BASE + 2 * _MIB + 2, out_dtype=FP32))
    with pytest.raises(ValueError, match="virtual address"):
        validate_gemv_spec(_spec(y_va=0))
    with pytest.raises(ValueError, match="output overlaps input w"):
        validate_gemv_spec(_spec(n=5, k=24, y_va=_BASE + 5 * 24 * 2 - 2))
    with pytest.raises(ValueError, match="output overlaps input x"):
        validate_gemv_spec(_spec(n=5, k=24, y_va=_BASE + _MIB - 8))
    # Touching but not overlapping is fine on both sides.
    validate_gemv_spec(_spec(n=5, k=24, y_va=_BASE + 5 * 24 * 2))
    validate_gemv_spec(_spec(n=5, k=24, y_va=_BASE + _MIB - 10))


def _fake_kernel(kernarg_segment_size: int = 256) -> AmdKernelImage:
    return AmdKernelImage(b"\0" * 256, 0, 0, 0, 0, 0, True, 0, 0, kernarg_segment_size, 0, 0)


def test_gemv_kernargs_pack_buffers_and_sizes() -> None:
    spec = _spec(n=2048, k=6144)
    packed = gemv_kernargs(_fake_kernel(), spec)
    assert GEMV_KERNARG_SIZE == 32
    assert packed == struct.pack("<3Q2I", _BASE, _BASE + _MIB, _BASE + 2 * _MIB, 2048, 6144).ljust(
        256, b"\0"
    )
    with pytest.raises(ValueError, match="kernarg"):
        gemv_kernargs(_fake_kernel(16), spec)


@pytest.mark.parametrize(
    ("n", "groups"),
    [
        (1, 1),
        (GEMV_ROWS_PER_GROUP - 1, 1),
        (GEMV_ROWS_PER_GROUP, 1),
        (GEMV_ROWS_PER_GROUP + 1, 2),
        (2048, 2048 // GEMV_ROWS_PER_GROUP),
        (151936, 151936 // GEMV_ROWS_PER_GROUP),
    ],
)
def test_gemv_launch_gives_every_row_one_wave(n: int, groups: int) -> None:
    assert GEMV_LOCAL_THREADS == 32 * GEMV_ROWS_PER_GROUP  # one 32-lane wave per row
    global_threads, local_threads = gemv_launch(_spec(n=n))
    assert local_threads == GEMV_LOCAL_THREADS
    assert global_threads == groups * GEMV_LOCAL_THREADS
    assert groups * GEMV_ROWS_PER_GROUP >= n > (groups - 1) * GEMV_ROWS_PER_GROUP


def test_gemv_source_is_the_block_plus_an_entry_point() -> None:
    for dtype in (BF16, FP16):
        for out_dtype in (None, FP32):
            source = gemv_kernel_source(dtype, out_dtype)
            assert GEMV_BLOCK_SOURCE in source
            assert 'extern "C"' not in GEMV_BLOCK_SOURCE
            assert source.count('extern "C"') == 1
    for name in ("gemv_stage_operand", "gemv_row_dot", "gemv_wave_row", "GEMV_MAX_K"):
        assert name in GEMV_BLOCK_SOURCE
    with pytest.raises(ValueError, match="BF16 or FP16"):
        gemv_kernel_source(FP32)
    with pytest.raises(ValueError, match="output dtype"):
        gemv_kernel_source(BF16, FP16)


@pytest.fixture(scope="module")
def _comgr() -> None:
    try:
        gemv_kernel(BF16)
    except Exception as error:  # noqa: BLE001 - any loader or device-library failure skips
        pytest.skip(f"COMGR cannot compile gfx1200 kernels here: {error}")


@pytest.mark.usefixtures("_comgr")
@pytest.mark.parametrize("dtype", [BF16, FP16], ids=str)
@pytest.mark.parametrize("out_fp32", [False, True], ids=["same", "fp32"])
def test_gemv_kernels_lint_clean_and_fit_a_slot(dtype: AmdElementwiseDType, out_fp32: bool) -> None:
    out_dtype = FP32 if out_fp32 else None
    report = lint_hip_kernel(gemv_kernel_source(dtype, out_dtype), max_lds_bytes=GEMV_LDS_BYTES)
    assert report.kernel_name == "gemv"
    assert report.vgpr_spill_count == report.sgpr_spill_count == 0
    assert report.private_segment_bytes == 0
    assert report.lds_bytes == GEMV_LDS_BYTES == GEMV_MAX_K * 4
    assert GEMV_KERNARG_SIZE <= report.kernarg_bytes <= AMD_STREAM_KERNARG_SLOT_SIZE
    kernel = gemv_kernel(dtype, out_dtype=out_dtype)
    assert kernel.wave32
    assert kernel.enable_dispatch_ptr == 0
    assert kernel.group_segment_size == GEMV_LDS_BYTES
    assert len(kernel.image) <= AMD_PERSISTENT_VECTOR_IMAGE_SLOT_SIZE
    assert gemv_kernel(dtype, out_dtype=out_dtype) is kernel  # cached per dtype, never per shape
    if not out_fp32:
        assert gemv_kernel(dtype, out_dtype=dtype) is kernel


@pytest.mark.usefixtures("_comgr")
def test_a_kernel_calling_none_of_the_block_helpers_compiles_strictly() -> None:
    # A kernel may use the block for its types and macros alone; strict compilation must not
    # reject the helpers it leaves uncalled (-Wunused-function under -Werror).
    entry = r"""
extern "C" __attribute__((global, amdgpu_flat_work_group_size(GEMV_THREADS, GEMV_THREADS)))
void copy_rows(unsigned long long x, unsigned long long y) {
  const gemv_u32 i = __builtin_amdgcn_workitem_id_x();
  ((GEMV_GLOBAL float*)y)[i] = ((const GEMV_GLOBAL float*)x)[i];
}
"""
    report = lint_hip_kernel("#define GEMV_W_BF16 1\n" + GEMV_BLOCK_SOURCE + entry)
    assert report.kernel_name == "copy_rows"
    assert report.lds_bytes == 0


@pytest.mark.parametrize("dtype", [BF16, FP16], ids=str)
@pytest.mark.parametrize("out_fp32", [False, True], ids=["same", "fp32"])
def test_fake_gemv_matches_a_pure_python_reference(
    dtype: AmdElementwiseDType, out_fp32: bool
) -> None:
    # Small integers: every product and partial sum is exact in FP32 and in the output dtype,
    # so a plain Python integer sum is the reference whatever order the model adds in.
    n, k = 37, 19
    weights = [[(3 * row + 5 * col) % 7 - 3 for col in range(k)] for row in range(n)]
    x = [(col % 5) - 2 for col in range(k)]
    expected = [sum(w * v for w, v in zip(row, x, strict=True)) for row in weights]
    out_dtype = FP32 if out_fp32 else None
    out = FP32 if out_fp32 else dtype
    context = FakeMemoryContext()
    w_va, x_va = context.allocate(n * k * 2), context.allocate(k * 2)
    y_va = context.allocate(n * out.element_size)
    context.write_va(w_va, torch.tensor(weights, dtype=_TORCH[dtype]).view(torch.uint8).numpy())
    context.write_va(x_va, torch.tensor(x, dtype=_TORCH[dtype]).view(torch.uint8).numpy())
    context.run_amd_gemv(dtype, (n, k), w_va, x_va, y_va, out_dtype=out_dtype)
    raw = bytearray(context.read_va(y_va, n * out.element_size))
    actual = torch.frombuffer(raw, dtype=_TORCH[out]).tolist()
    assert actual == expected
    (call,) = context.gemv_calls
    assert call == AmdGemvSpec(dtype, n, k, w_va, x_va, y_va, out_dtype)


def test_fake_gemv_rounds_once_from_fp32() -> None:
    # 256 + 1 is a BF16 tie (rounds to 256); summing in BF16 element by element would also
    # land on 256, so the row below separates one final rounding from per-step rounding.
    n, k = 2, 4
    weights = torch.tensor([[256.0, 1.0, 1.0, 0.0], [256.0, 1.0, 0.0, 0.0]], dtype=torch.bfloat16)
    x = torch.ones(k, dtype=torch.bfloat16)
    context = FakeMemoryContext()
    w_va, x_va, y_va = context.allocate(n * k * 2), context.allocate(k * 2), context.allocate(4)
    context.write_va(w_va, weights.view(torch.uint8).numpy())
    context.write_va(x_va, x.view(torch.uint8).numpy())
    context.run_amd_gemv(BF16, (n, k), w_va, x_va, y_va)
    actual = torch.frombuffer(bytearray(context.read_va(y_va, 4)), dtype=torch.bfloat16).tolist()
    assert actual == [258.0, 256.0]  # 256 + 1 + 1 per step would give 256
