import itertools

import pytest

from chestnut_runtime.amd_generic import (
    _INPUTS,
    AMD_GENERIC_KERNARG_SIZE,
    AmdGenericOperation,
    _Signature,
    generic_kernel,
    generic_kernel_source,
)
from chestnut_runtime.amd_im2col import (
    _KERNEL_BODIES,
    AMD_IM2COL_LDS_BYTES,
    AmdIm2ColOperation,
    all_im2col_signatures,
    im2col_kernel_source,
)
from chestnut_runtime.amd_kernel_lint import (
    HARD_MAX_KERNARG_BYTES,
    KernelAuditReport,
    lint_hip_kernel,
)
from chestnut_runtime.amd_matmul import (
    FP32_MATMUL_LDS_BYTES,
    WMMA_MATMUL_LDS_BYTES,
    fp32_matmul_kernel_source,
    wmma_matmul_kernel_source,
)
from chestnut_runtime.amd_persistent_vector import AMD_PERSISTENT_VECTOR_IMAGE_SLOT_SIZE
from chestnut_runtime.amd_reduce import (
    AMD_REDUCE_LDS_BYTES,
    _ReduceSignature,
    reduce_kernel_source,
)
from chestnut_runtime.amd_scan import (
    AMD_COMPACT_KERNARG_SIZE,
    AMD_SCAN_LDS_BYTES,
    CompactSignature,
    ScanSignature,
    compact_kernel_source,
    scan_kernel_source,
)
from chestnut_runtime.amd_scatter import (
    AMD_SCATTER_MAX_LDS_BYTES,
    all_scatter_signatures,
    scatter_kernel_source,
)
from chestnut_runtime.amd_sort import AMD_SORT_LDS_BYTES, sort_kernel_source
from chestnut_runtime.amd_vector import (
    _OPERATIONS,
    VECTOR_ADD_SOURCE,
    AmdConvSpec,
    AmdElementwiseDType,
    AmdElementwiseOperation,
    AmdMatmulSpec,
    _elementwise_kernel,
    _elementwise_kernel_source,
)
from chestnut_runtime.amd_wmma import wmma_kernel_source

_MATMUL_SPECS = (AmdMatmulSpec(2, 3, 4, 3, 1, 4, 1), AmdMatmulSpec(64, 64, 64, 1, 64, 64, 1))
_CONV_SPECS = (
    AmdConvSpec(1, 2, 3, 5, 5, 3, 3, 1, 1, 1, 1),
    AmdConvSpec(4, 3, 3, 5, 6, 1, 1, 1, 1, 0, 0),
    AmdConvSpec(4, 8, 8, 8, 8, 3, 3, 2, 2, 1, 1),
    AmdConvSpec(2, 16, 16, 4, 4, 2, 2, 2, 2, 0, 0),
)


def _variants() -> list[tuple[AmdElementwiseOperation, AmdElementwiseDType, object]]:
    variants: list[tuple[AmdElementwiseOperation, AmdElementwiseDType, object]] = []
    for operation, info in _OPERATIONS.items():
        specs: tuple[object, ...] = {
            AmdMatmulSpec: _MATMUL_SPECS,
            AmdConvSpec: _CONV_SPECS,
        }.get(info.spec, (None,))
        variants.extend((operation, dtype, spec) for dtype in sorted(info.dtypes) for spec in specs)
    return variants


@pytest.fixture(scope="module")
def _comgr() -> None:
    try:
        _elementwise_kernel(AmdElementwiseOperation.ADD, "gfx1200")
    except Exception as error:  # noqa: BLE001 - any loader or device-library failure skips
        pytest.skip(f"COMGR cannot compile gfx1200 kernels here: {error}")


@pytest.mark.usefixtures("_comgr")
@pytest.mark.parametrize(("operation", "dtype", "spec"), _variants(), ids=str)
def test_kernel_compiles_without_scratch(
    operation: AmdElementwiseOperation, dtype: AmdElementwiseDType, spec: object
) -> None:
    kernel = _elementwise_kernel(
        operation,
        "gfx1200",
        matmul_spec=spec if isinstance(spec, AmdMatmulSpec) else None,
        conv_spec=spec if isinstance(spec, AmdConvSpec) else None,
        dtype=dtype,
    )
    assert kernel.private_segment_size == 0
    assert not kernel.enable_private_segment_sgpr


def _generic_signatures() -> list[_Signature]:
    dtypes = sorted(AmdElementwiseDType)
    signatures = []
    for output, first, second in itertools.product(dtypes, repeat=3):
        floating = {output, first, second} & {
            AmdElementwiseDType.FP32,
            AmdElementwiseDType.FP16,
            AmdElementwiseDType.BF16,
        }
        compute = AmdElementwiseDType.FP32 if floating else AmdElementwiseDType.INT64
        signatures.append(_Signature(output, first, second, second, compute))
    return signatures


@pytest.mark.usefixtures("_comgr")
@pytest.mark.parametrize("signature", _generic_signatures(), ids=str)
def test_generic_kernel_compiles_without_scratch(signature: _Signature) -> None:
    kernel = generic_kernel(signature)
    assert kernel.private_segment_size == 0
    assert not kernel.enable_private_segment_sgpr
    assert kernel.kernarg_segment_size >= AMD_GENERIC_KERNARG_SIZE
    assert len(kernel.image) <= AMD_PERSISTENT_VECTOR_IMAGE_SLOT_SIZE


@pytest.mark.usefixtures("_comgr")
@pytest.mark.parametrize(
    "signature",
    [
        _Signature(*(AmdElementwiseDType.BF16,) * 4, AmdElementwiseDType.FP32),
        _Signature(
            AmdElementwiseDType.FP32,
            AmdElementwiseDType.BF16,
            AmdElementwiseDType.FP32,
            AmdElementwiseDType.FP32,
            AmdElementwiseDType.FP32,
        ),
        _Signature(
            AmdElementwiseDType.BF16,
            AmdElementwiseDType.FP32,
            AmdElementwiseDType.BF16,
            AmdElementwiseDType.BF16,
            AmdElementwiseDType.FP32,
        ),
    ],
    ids=str,
)
def test_bf16_signatures_compile_without_scratch(signature: _Signature) -> None:
    kernel = generic_kernel(signature)
    assert kernel.private_segment_size == 0


_D = AmdElementwiseDType
_STRICT_LINT_FLAGS = ("-Wcast-qual",)


def _assert_audit_headroom(
    report: KernelAuditReport,
    *,
    max_vgprs: int = 240,
    max_allocated_vgprs: int = 240,
    forbid_f64: bool = False,
) -> None:
    assert report.isa_text
    assert report.vgpr_spill_count == 0
    assert report.sgpr_spill_count == 0
    assert report.vgpr_count <= max_vgprs, report.summary_line()
    assert report.allocated_vgprs <= max_allocated_vgprs, report.summary_line()
    if forbid_f64:
        assert "_f64" not in report.isa_text, report.summary_line()


def _lint_mixed_signatures() -> None:
    mixed_generic = (
        _Signature(_D.BOOL, _D.INT64, _D.INT64, _D.INT64, _D.INT64),
        _Signature(_D.FP32, _D.BF16, _D.FP16, _D.FP32, _D.FP32),
        _Signature(_D.UINT8, _D.FP32, _D.FP32, _D.FP32, _D.FP32),
        _Signature(_D.INT64, _D.FP32, _D.INT64, _D.FP32, _D.FP32),
    )
    for gen_sig in mixed_generic:
        _assert_audit_headroom(
            lint_hip_kernel(
                generic_kernel_source(gen_sig),
                extra_flags=_STRICT_LINT_FLAGS,
                include_isa=True,
            ),
            forbid_f64=True,
        )

    mixed_reduce = (
        _ReduceSignature(_D.FP32, _D.BF16, _D.FP32),
        _ReduceSignature(_D.INT64, _D.FP32, _D.FP32),
        _ReduceSignature(_D.INT64, _D.INT32, _D.INT64),
        _ReduceSignature(_D.UINT8, _D.FP32, _D.FP32),
    )
    for red_sig in mixed_reduce:
        _assert_audit_headroom(
            lint_hip_kernel(
                reduce_kernel_source(red_sig),
                max_lds_bytes=AMD_REDUCE_LDS_BYTES,
                extra_flags=_STRICT_LINT_FLAGS,
                include_isa=True,
            )
        )

    mixed_scan = (
        ScanSignature(_D.FP32, _D.BF16, _D.FP32),
        ScanSignature(_D.INT64, _D.BOOL, _D.INT64),
        ScanSignature(_D.INT64, _D.INT32, _D.INT64),
        ScanSignature(_D.UINT8, _D.FP32, _D.FP32),
    )
    for sc_sig in mixed_scan:
        _assert_audit_headroom(
            lint_hip_kernel(
                scan_kernel_source(sc_sig),
                max_lds_bytes=AMD_SCAN_LDS_BYTES,
                extra_flags=_STRICT_LINT_FLAGS,
                include_isa=True,
            )
        )

    mixed_compact = (
        CompactSignature(_D.INT64, _D.FP32, _D.BOOL),
        CompactSignature(_D.INT64, _D.BF16, _D.BOOL),
        CompactSignature(_D.INT64, _D.INT32, _D.BOOL),
        CompactSignature(_D.FP32, _D.FP32, _D.INT64),
    )
    for cp_sig in mixed_compact:
        cp_report = lint_hip_kernel(
            compact_kernel_source(cp_sig),
            max_lds_bytes=AMD_SCAN_LDS_BYTES,
            extra_flags=_STRICT_LINT_FLAGS,
            include_isa=True,
        )
        _assert_audit_headroom(cp_report)
        assert cp_report.kernarg_bytes >= AMD_COMPACT_KERNARG_SIZE


@pytest.mark.usefixtures("_comgr")
def test_all_repository_kernels_pass_strict_hip_lint() -> None:
    _assert_audit_headroom(
        lint_hip_kernel(
            VECTOR_ADD_SOURCE,
            max_kernarg_bytes=HARD_MAX_KERNARG_BYTES,
            extra_flags=_STRICT_LINT_FLAGS,
            include_isa=True,
        )
    )
    mspec = AmdMatmulSpec(16, 16, 16, 16, 1, 16, 1)
    cspec = AmdConvSpec(2, 3, 4, 8, 8, 3, 3, 1, 1, 1, 1)
    for operation, info in _OPERATIONS.items():
        for dtype in sorted(info.dtypes):
            _assert_audit_headroom(
                lint_hip_kernel(
                    _elementwise_kernel_source(
                        operation,
                        matmul_spec=mspec if info.spec is AmdMatmulSpec else None,
                        conv_spec=cspec if info.spec is AmdConvSpec else None,
                        dtype=dtype,
                    ),
                    extra_flags=_STRICT_LINT_FLAGS,
                    include_isa=True,
                )
            )

    for dtype in sorted(_D):
        floating = dtype in {_D.FP32, _D.FP16, _D.BF16}
        compute = _D.FP32 if floating else _D.INT64
        _assert_audit_headroom(
            lint_hip_kernel(
                generic_kernel_source(_Signature(dtype, dtype, dtype, dtype, compute)),
                extra_flags=_STRICT_LINT_FLAGS,
                include_isa=True,
            ),
            forbid_f64=True,
        )
        _assert_audit_headroom(
            lint_hip_kernel(
                reduce_kernel_source(_ReduceSignature(dtype, dtype, compute)),
                max_lds_bytes=AMD_REDUCE_LDS_BYTES,
                extra_flags=_STRICT_LINT_FLAGS,
                include_isa=True,
            )
        )
        _assert_audit_headroom(
            lint_hip_kernel(
                scan_kernel_source(ScanSignature(dtype, dtype, compute)),
                max_lds_bytes=AMD_SCAN_LDS_BYTES,
                extra_flags=_STRICT_LINT_FLAGS,
                include_isa=True,
            )
        )
        compact_report = lint_hip_kernel(
            compact_kernel_source(CompactSignature(dtype, dtype, _D.BOOL)),
            max_lds_bytes=AMD_SCAN_LDS_BYTES,
            extra_flags=_STRICT_LINT_FLAGS,
            include_isa=True,
        )
        _assert_audit_headroom(compact_report)
        assert compact_report.kernarg_bytes >= AMD_COMPACT_KERNARG_SIZE

    _lint_mixed_signatures()

    for wmma_dt in (_D.BF16, _D.FP16):
        for out_dt in (wmma_dt, _D.FP32):
            _assert_audit_headroom(
                lint_hip_kernel(
                    wmma_matmul_kernel_source(wmma_dt, out_dt),
                    max_lds_bytes=WMMA_MATMUL_LDS_BYTES,
                    extra_flags=_STRICT_LINT_FLAGS,
                    include_isa=True,
                ),
                max_vgprs=225,
                max_allocated_vgprs=224,
            )
    _assert_audit_headroom(
        lint_hip_kernel(
            fp32_matmul_kernel_source(),
            max_lds_bytes=FP32_MATMUL_LDS_BYTES,
            extra_flags=_STRICT_LINT_FLAGS,
            include_isa=True,
        )
    )
    _assert_audit_headroom(
        lint_hip_kernel(
            wmma_kernel_source(256),
            max_lds_bytes=36864,
            extra_flags=_STRICT_LINT_FLAGS,
            include_isa=True,
        ),
        max_allocated_vgprs=248,
    )

    for sort_dt in sorted(_D):
        _assert_audit_headroom(
            lint_hip_kernel(
                sort_kernel_source(sort_dt),
                max_lds_bytes=AMD_SORT_LDS_BYTES,
                extra_flags=_STRICT_LINT_FLAGS,
                include_isa=True,
            )
        )
    for scatter_sig in all_scatter_signatures():
        _assert_audit_headroom(
            lint_hip_kernel(
                scatter_kernel_source(scatter_sig),
                max_lds_bytes=AMD_SCATTER_MAX_LDS_BYTES,
                extra_flags=_STRICT_LINT_FLAGS,
                include_isa=True,
            )
        )
    for im2col_sig in all_im2col_signatures():
        _assert_audit_headroom(
            lint_hip_kernel(
                im2col_kernel_source(im2col_sig),
                max_lds_bytes=AMD_IM2COL_LDS_BYTES,
                extra_flags=_STRICT_LINT_FLAGS,
                include_isa=True,
            )
        )


def test_operation_dispatch_tables_cover_all_enum_members() -> None:
    assert set(_OPERATIONS) == set(AmdElementwiseOperation)
    assert set(_INPUTS) == set(AmdGenericOperation)
    assert set(_KERNEL_BODIES) == set(AmdIm2ColOperation)
