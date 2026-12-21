import struct
from dataclasses import replace

import pytest
import torch

from chestnut_runtime import AmdElementwiseDType, AmdKernelImage
from chestnut_runtime.amd_matmul import (
    FP32_MATMUL_KERNARG_SIZE,
    FP32_MATMUL_LDS_BYTES,
    FP32_MATMUL_LOCAL_THREADS,
    FP32_MATMUL_TILE_M,
    FP32_MATMUL_TILE_N,
    WMMA_MATMUL_KERNARG_SIZE,
    WMMA_MATMUL_LOCAL_THREADS,
    WMMA_MATMUL_TILE_M,
    WMMA_MATMUL_TILE_N,
    AmdFp32MatmulSpec,
    AmdMatmulOperand,
    AmdWmmaMatmulSpec,
    fp32_matmul_flags,
    fp32_matmul_kernargs,
    fp32_matmul_kernel,
    fp32_matmul_launch,
    validate_fp32_matmul_spec,
    validate_wmma_matmul_spec,
    wmma_matmul_kernargs,
    wmma_matmul_kernel,
    wmma_matmul_launch,
)
from chestnut_runtime.amd_persistent_vector import AMD_PERSISTENT_VECTOR_IMAGE_SLOT_SIZE
from chestnut_runtime.amd_stream import AMD_STREAM_KERNARG_SLOT_SIZE
from chestnut_runtime.amd_vm import VIRTUAL_ADDRESS_BASE
from tests.fakes.memory_context import FakeMemoryContext

BF16 = AmdElementwiseDType.BF16
FP16 = AmdElementwiseDType.FP16
_BASE = VIRTUAL_ADDRESS_BASE + (1 << 24)
_MIB = 1 << 20
_FLAG_A_MN, _FLAG_A_VEC, _FLAG_B_MN, _FLAG_B_VEC, _FLAG_C_VEC = 1, 2, 4, 8, 16
_U32_MAX = 0xFFFFFFFF


def _contiguous(
    va: int, rows: int, columns: int, batch_stride: int | None = None
) -> AmdMatmulOperand:
    return AmdMatmulOperand(
        va, (rows * columns if batch_stride is None else batch_stride, columns, 1)
    )


def _spec(  # noqa: PLR0913 - one matmul's sizes and operands
    batch: int = 1,
    m: int = 4,
    n: int = 5,
    k: int = 6,
    *,
    dtype: AmdElementwiseDType = BF16,
    a: AmdMatmulOperand | None = None,
    b: AmdMatmulOperand | None = None,
    c: AmdMatmulOperand | None = None,
) -> AmdWmmaMatmulSpec:
    return AmdWmmaMatmulSpec(
        dtype,
        batch,
        m,
        n,
        k,
        _contiguous(_BASE, m, k) if a is None else a,
        _contiguous(_BASE + _MIB, k, n) if b is None else b,
        _contiguous(_BASE + 2 * _MIB, m, n) if c is None else c,
    )


@pytest.fixture(scope="module")
def _comgr() -> None:
    try:
        wmma_matmul_kernel(BF16)
    except Exception as error:  # noqa: BLE001 - any loader or device-library failure skips
        pytest.skip(f"COMGR cannot compile gfx1200 kernels here: {error}")


@pytest.mark.usefixtures("_comgr")
@pytest.mark.parametrize("dtype", [BF16, FP16], ids=str)
def test_wmma_kernels_compile_without_scratch_and_fit_a_slot(dtype: AmdElementwiseDType) -> None:
    kernel = wmma_matmul_kernel(dtype)
    assert kernel.private_segment_size == 0
    assert kernel.enable_private_segment_sgpr == 0
    assert kernel.enable_dispatch_ptr == 0
    assert kernel.wave32
    assert len(kernel.image) <= AMD_PERSISTENT_VECTOR_IMAGE_SLOT_SIZE
    assert WMMA_MATMUL_KERNARG_SIZE <= kernel.kernarg_segment_size <= AMD_STREAM_KERNARG_SLOT_SIZE
    assert wmma_matmul_kernel(dtype) is kernel  # cached per dtype, never per shape


def test_wmma_spec_validation() -> None:
    with pytest.raises(ValueError, match="BF16 or FP16"):
        validate_wmma_matmul_spec(_spec(dtype=AmdElementwiseDType.FP32))
    with pytest.raises(ValueError, match="positive"):
        validate_wmma_matmul_spec(_spec(m=0))
    with pytest.raises(ValueError, match="positive"):
        validate_wmma_matmul_spec(_spec(k=_U32_MAX + 1))
    with pytest.raises(ValueError, match="zero stride"):
        validate_wmma_matmul_spec(_spec(c=AmdMatmulOperand(_BASE + 2 * _MIB, (20, 0, 1))))
    with pytest.raises(ValueError, match="overlaps"):
        validate_wmma_matmul_spec(_spec(c=_contiguous(_BASE + 8, 4, 5)))

    batch, m, n, k = 3, 7, 9, 11
    a = AmdMatmulOperand(_BASE, (m * k, k, 1))
    b = AmdMatmulOperand(_BASE + _MIB, (0, 1, k))  # one transposed matrix shared by every batch
    c = AmdMatmulOperand(_BASE + 2 * _MIB, (m * n, n, 1))
    spans = validate_wmma_matmul_spec(_spec(batch, m, n, k, a=a, b=b, c=c))
    assert spans == (
        (_BASE, batch * m * k * 2),
        (_BASE + _MIB, k * n * 2),
        (_BASE + 2 * _MIB, batch * m * n * 2),
    )


def test_wmma_validation_rejects_self_overlapping_output_and_bad_operands() -> None:
    with pytest.raises(ValueError, match="overlaps itself"):
        validate_wmma_matmul_spec(_spec(c=AmdMatmulOperand(_BASE + 2 * _MIB, (20, 1, 1))))
    with pytest.raises(ValueError, match="strides"):
        validate_wmma_matmul_spec(_spec(a=AmdMatmulOperand(_BASE, (24, -6, 1))))
    with pytest.raises(ValueError, match="aligned"):
        validate_wmma_matmul_spec(_spec(a=_contiguous(_BASE + 1, 4, 6)))
    with pytest.raises(TypeError, match="AmdMatmulOperand"):
        validate_wmma_matmul_spec(replace(_spec(), b=(_BASE, (0, 5, 1))))
    with pytest.raises(ValueError, match="32-bit byte offsets"):
        validate_wmma_matmul_spec(
            _spec(m=(1 << 16) + 1, k=1 << 15, a=_contiguous(_BASE, (1 << 16) + 1, 1 << 15))
        )
    # Inputs may alias each other: A @ A^T reads one buffer twice.
    shared = AmdMatmulOperand(_BASE, (24, 6, 1))
    transposed = AmdMatmulOperand(_BASE, (24, 1, 6))
    validate_wmma_matmul_spec(_spec(m=4, n=4, k=6, a=shared, b=transposed))


@pytest.mark.parametrize(("m", "n"), [(1, 1), (65, 65), (256, 384), (16, 17)])
def test_wmma_launch_covers_edge_tiles(m: int, n: int) -> None:
    batch = 2
    global_threads, local_threads = wmma_matmul_launch(_spec(batch, m, n, 8))
    assert local_threads == WMMA_MATMUL_LOCAL_THREADS
    assert global_threads % local_threads == 0
    workgroups = global_threads // local_threads
    tiles_m = -(-m // WMMA_MATMUL_TILE_M)
    tiles_n = -(-n // WMMA_MATMUL_TILE_N)
    assert workgroups == batch * tiles_m * tiles_n
    covered = {
        (group // (tiles_m * tiles_n), group % (tiles_m * tiles_n) // tiles_n, group % tiles_n)
        for group in range(workgroups)
    }
    for row in (0, m - 1):
        for column in (0, n - 1):
            for index in range(batch):
                tile = (index, row // WMMA_MATMUL_TILE_M, column // WMMA_MATMUL_TILE_N)
                assert tile in covered


def test_wmma_launch_rejects_more_workgroups_than_a_dispatch_counts() -> None:
    huge = _spec(1 << 16, 1 << 12, 1 << 12, 1, a=AmdMatmulOperand(_BASE, (0, 0, 0)))
    huge = replace(huge, b=AmdMatmulOperand(_BASE, (0, 0, 0)))
    with pytest.raises(ValueError, match="workgroups"):
        validate_wmma_matmul_spec(huge)


def _flags(kernargs: bytes) -> int:
    return int(struct.unpack_from("<I", kernargs, WMMA_MATMUL_KERNARG_SIZE - 8)[0])


def _fake_kernel(kernarg_segment_size: int = 256) -> AmdKernelImage:
    return AmdKernelImage(b"\0" * 256, 0, 0, 0, 0, 0, True, 0, 0, kernarg_segment_size, 0, 0)


def test_wmma_kernargs_pack_sizes_strides_and_load_modes() -> None:
    m, n, k = 64, 48, 32
    kernel = _fake_kernel()
    spec = _spec(2, m, n, k, a=_contiguous(_BASE, m, k), b=_contiguous(_BASE + _MIB, k, n))
    packed = wmma_matmul_kernargs(kernel, spec)
    assert len(packed) == kernel.kernarg_segment_size
    fields = struct.unpack_from("<3Q9q8I", packed)
    assert fields[:3] == (_BASE, _BASE + _MIB, _BASE + 2 * _MIB)
    assert fields[3:12] == (m * k, k, 1, k * n, n, 1, m * n, n, 1)
    assert fields[12:18] == (m, n, k, 2, 1, 1)
    # A rows are k-contiguous; B rows are n-contiguous, so B transposes through registers.
    assert fields[18] == _FLAG_A_VEC | _FLAG_B_MN | _FLAG_B_VEC | _FLAG_C_VEC

    transposed = _spec(
        1,
        m,
        n,
        k,
        a=AmdMatmulOperand(_BASE, (0, 1, m)),
        b=AmdMatmulOperand(_BASE + _MIB, (0, 1, k)),
    )
    assert (
        _flags(wmma_matmul_kernargs(kernel, transposed))
        == _FLAG_A_MN | _FLAG_A_VEC | _FLAG_B_VEC | _FLAG_C_VEC
    )

    odd_rows = _spec(1, m, n, 65, a=_contiguous(_BASE, m, 65), b=_contiguous(_BASE + _MIB, 65, n))
    # 130-byte A rows defeat vector loads; B rows of 48 elements keep them.
    assert _flags(wmma_matmul_kernargs(kernel, odd_rows)) == _FLAG_B_MN | _FLAG_B_VEC | _FLAG_C_VEC

    unaligned = _spec(1, m, n, k, a=_contiguous(_BASE + 2, m, k))
    assert _flags(wmma_matmul_kernargs(kernel, unaligned)) & _FLAG_A_VEC == 0

    strided = _spec(1, m, n, k, a=AmdMatmulOperand(_BASE, (0, 2 * k, 2)))
    assert _flags(wmma_matmul_kernargs(kernel, strided)) & (_FLAG_A_MN | _FLAG_A_VEC) == 0

    column_major_c = _spec(1, m, n, k, c=AmdMatmulOperand(_BASE + 2 * _MIB, (m * n, 1, m)))
    assert _flags(wmma_matmul_kernargs(kernel, column_major_c)) & _FLAG_C_VEC == 0

    with pytest.raises(ValueError, match="kernarg"):
        wmma_matmul_kernargs(_fake_kernel(64), spec)


def _bf16_bytes(tensor: torch.Tensor) -> bytes:
    return bytes(tensor.contiguous().view(torch.int16).numpy().tobytes())


def test_fake_wmma_matches_cpu_bf16() -> None:
    batch, m, n, k = 2, 65, 64, 17
    generator = torch.Generator().manual_seed(20261104)
    a = torch.randn(batch, m, k, generator=generator).to(torch.bfloat16)
    b_t = torch.randn(n, k, generator=generator).to(torch.bfloat16)  # shared and transposed
    context = FakeMemoryContext()
    a_va, b_va = context.allocate(a.numel() * 2), context.allocate(b_t.numel() * 2)
    c_va = context.allocate(batch * m * n * 2)
    context.write_va(a_va, _bf16_bytes(a))
    context.write_va(b_va, _bf16_bytes(b_t))
    context.run_amd_wmma_matmul(
        BF16, (batch, m, n, k), (a_va, (m * k, k, 1)), (b_va, (0, 1, k)), (c_va, (m * n, n, 1))
    )
    raw = bytearray(context.read_va(c_va, batch * m * n * 2))
    actual = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(batch, m, n)
    expected = (a.float() @ b_t.float().t()).to(torch.bfloat16)
    assert torch.equal(actual, expected)
    assert len(context.wmma_calls) == 1
    call = context.wmma_calls[0]
    assert (call.dtype, call.batch, call.m, call.n, call.k) == (BF16, batch, m, n, k)
    assert call.b == AmdMatmulOperand(b_va, (0, 1, k))


FP32 = AmdElementwiseDType.FP32


@pytest.mark.usefixtures("_comgr")
@pytest.mark.parametrize("dtype", [BF16, FP16], ids=str)
def test_wmma_fp32_output_signature(dtype: AmdElementwiseDType) -> None:
    kernel = wmma_matmul_kernel(dtype, out_dtype=FP32)
    assert kernel.private_segment_size == 0
    assert kernel.enable_private_segment_sgpr == 0
    assert kernel.enable_dispatch_ptr == 0
    assert kernel.wave32
    assert kernel.group_segment_size == wmma_matmul_kernel(dtype).group_segment_size
    assert len(kernel.image) <= AMD_PERSISTENT_VECTOR_IMAGE_SLOT_SIZE
    assert WMMA_MATMUL_KERNARG_SIZE <= kernel.kernarg_segment_size <= AMD_STREAM_KERNARG_SLOT_SIZE
    assert kernel is not wmma_matmul_kernel(dtype)
    assert wmma_matmul_kernel(dtype, out_dtype=FP32) is kernel
    assert wmma_matmul_kernel(dtype, out_dtype=dtype) is wmma_matmul_kernel(dtype)

    # The output span counts four-byte elements and needs four-byte alignment.
    batch, m, n, k = 2, 65, 64, 17
    c = AmdMatmulOperand(_BASE + 2 * _MIB, (m * n, n, 1))
    spec = replace(_spec(batch, m, n, k, dtype=dtype, c=c), out_dtype=FP32)
    assert validate_wmma_matmul_spec(spec)[2] == (c.va, batch * m * n * 4)
    with pytest.raises(ValueError, match="aligned to 4"):
        validate_wmma_matmul_spec(replace(spec, c=replace(c, va=c.va + 2)))
    other = FP16 if dtype is BF16 else BF16
    with pytest.raises(ValueError, match="output dtype"):
        validate_wmma_matmul_spec(replace(spec, out_dtype=other))
    # 2**31 FP32 elements no longer fit 32-bit byte offsets.
    with pytest.raises(ValueError, match="32-bit byte offsets"):
        validate_wmma_matmul_spec(
            replace(
                _spec(
                    m=1 << 15, n=1 << 16, k=1, dtype=dtype, c=_contiguous(_BASE, 1 << 15, 1 << 16)
                ),
                a=_contiguous(_BASE + (1 << 34), 1 << 15, 1),
                b=_contiguous(_BASE + (1 << 34) + _MIB, 1, 1 << 16),
                out_dtype=FP32,
            )
        )
    # Vector stores are a 16-bit output path only.
    assert _flags(wmma_matmul_kernargs(kernel, spec)) & _FLAG_C_VEC == 0
    assert _flags(wmma_matmul_kernargs(kernel, replace(spec, out_dtype=None))) & _FLAG_C_VEC

    torch_dtype = torch.bfloat16 if dtype is BF16 else torch.float16
    generator = torch.Generator().manual_seed(20261105)
    a = torch.randn(batch, m, k, generator=generator).to(torch_dtype)
    b_t = torch.randn(n, k, generator=generator).to(torch_dtype)
    context = FakeMemoryContext()
    a_va, b_va = context.allocate(a.numel() * 2), context.allocate(b_t.numel() * 2)
    c_va = context.allocate(batch * m * n * 4)
    context.write_va(a_va, _bf16_bytes(a))
    context.write_va(b_va, _bf16_bytes(b_t))
    context.run_amd_wmma_matmul(
        dtype,
        (batch, m, n, k),
        (a_va, (m * k, k, 1)),
        (b_va, (0, 1, k)),
        (c_va, (m * n, n, 1)),
        out_dtype=FP32,
    )
    raw = bytearray(context.read_va(c_va, batch * m * n * 4))
    actual = torch.frombuffer(raw, dtype=torch.float32).reshape(batch, m, n)
    expected = a.float() @ b_t.float().t()
    assert torch.equal(actual, expected)
    assert not torch.equal(actual, expected.to(torch_dtype).float())  # really unrounded
    assert context.wmma_calls[-1].out_dtype is FP32


def test_fp32_matmul_validation_flags_kernargs_and_fake_reference() -> None:
    batch, m, n, k = 3, 65, 70, 33
    bias_stride = 2
    a = _contiguous(_BASE, m, k)
    b = _contiguous(_BASE + _MIB, k, n)
    c = _contiguous(_BASE + 2 * _MIB, m, n)
    bias_va = _BASE + 3 * _MIB
    spec = AmdFp32MatmulSpec(batch, m, n, k, a, b, c, bias_va=bias_va, bias_stride=bias_stride)

    spans = validate_fp32_matmul_spec(spec)
    assert spans == (
        (c.va, batch * m * n * 4),
        (a.va, batch * m * k * 4),
        (b.va, batch * k * n * 4),
        (bias_va, (1 + (n - 1) * bias_stride) * 4),
    )
    global_threads, local_threads = fp32_matmul_launch(spec)
    assert local_threads == FP32_MATMUL_LOCAL_THREADS
    tiles_m = -(-m // FP32_MATMUL_TILE_M)
    tiles_n = -(-n // FP32_MATMUL_TILE_N)
    assert global_threads == batch * tiles_m * tiles_n * FP32_MATMUL_LOCAL_THREADS

    assert fp32_matmul_flags(spec) == 0
    transposed_ab = replace(
        spec,
        a=AmdMatmulOperand(_BASE, (m * k, 1, m)),
        b=AmdMatmulOperand(_BASE + _MIB, (k * n, 1, k)),
    )
    assert fp32_matmul_flags(transposed_ab) == (_FLAG_A_MN | _FLAG_A_VEC)

    fake_kernel = _fake_kernel()
    packed = fp32_matmul_kernargs(fake_kernel, spec)
    assert len(packed) == fake_kernel.kernarg_segment_size
    fields = struct.unpack_from("<4Q10q8I", packed)
    assert fields[:4] == (a.va, b.va, c.va, bias_va)
    assert fields[13] == bias_stride
    assert fields[14:20] == (m, n, k, batch, tiles_m, tiles_n)

    with pytest.raises(ValueError, match="overlaps input bias"):
        validate_fp32_matmul_spec(replace(spec, bias_va=c.va + 16))
    with pytest.raises(ValueError, match="zero stride"):
        validate_fp32_matmul_spec(replace(spec, c=AmdMatmulOperand(c.va, (0, n, 1))))

    generator = torch.Generator().manual_seed(20261203)
    a_t = torch.randn(batch, m, k, generator=generator)
    b_t = torch.randn(n, k, generator=generator)
    bias_t = torch.randn(2 * n, generator=generator)
    context = FakeMemoryContext()
    a_va = context.allocate(a_t.numel() * 4)
    b_va = context.allocate(b_t.numel() * 4)
    c_va = context.allocate(batch * m * n * 4)
    b_bias_va = context.allocate(bias_t.numel() * 4)
    context.write_va(a_va, a_t.numpy().tobytes())
    context.write_va(b_va, b_t.numpy().tobytes())
    context.write_va(b_bias_va, bias_t.numpy().tobytes())
    context.run_amd_fp32_matmul(
        (batch, m, n, k),
        (a_va, (m * k, k, 1)),
        (b_va, (0, 1, k)),
        (c_va, (m * n, n, 1)),
        bias_va=b_bias_va,
        bias_stride=2,
    )
    assert context.wmma_calls == []
    assert len(context.fp32_matmul_calls) == 1
    actual = torch.frombuffer(
        bytearray(context.read_va(c_va, batch * m * n * 4)), dtype=torch.float32
    ).reshape(batch, m, n)
    expected = a_t @ b_t.t() + bias_t[::2].reshape(1, 1, n)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.usefixtures("_comgr")
def test_fp32_matmul_kernel_descriptor_and_caching() -> None:
    kernel = fp32_matmul_kernel()
    assert fp32_matmul_kernel() is kernel
    assert kernel.wave32
    assert kernel.private_segment_size == 0
    assert kernel.enable_private_segment_sgpr == 0
    assert kernel.enable_dispatch_ptr == 0
    assert kernel.group_segment_size == FP32_MATMUL_LDS_BYTES
    assert FP32_MATMUL_KERNARG_SIZE <= kernel.kernarg_segment_size <= AMD_STREAM_KERNARG_SLOT_SIZE
    assert len(kernel.image) <= AMD_PERSISTENT_VECTOR_IMAGE_SLOT_SIZE
