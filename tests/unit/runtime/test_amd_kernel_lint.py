from dataclasses import replace

import pytest

from chestnut_runtime.amd_compiler import (
    RSRC2_SCRATCH_EN,
    RSRC2_TRAP_PRESENT,
    AmdKernelImage,
    CompileError,
    HsacoError,
    KernelCodeProperties,
)
from chestnut_runtime.amd_kernel_lint import (
    DEFAULT_MAX_IMAGE_BYTES,
    DEFAULT_MAX_KERNARG_BYTES,
    DEFAULT_MAX_LDS_BYTES,
    HARD_MAX_LDS_BYTES,
    STRICT_HIP_WARNING_FLAGS,
    KernelLintError,
    audit_kernel_image,
    decode_rsrc1_registers,
    lint_hip_kernel,
)

_VALID_LDS_KERNEL = r"""
struct TestArgs {
  unsigned long long out;
  unsigned long long inp;
  unsigned int n;
  unsigned int pad;
};

extern "C" __attribute__((global, amdgpu_flat_work_group_size(256, 256)))
void valid_lds_scan(TestArgs args) {
  __attribute__((shared, aligned(16))) float lds[256];
  const unsigned int tid = __builtin_amdgcn_workitem_id_x();
  const unsigned int wg = __builtin_amdgcn_workgroup_id_x();
  const unsigned long long gid = (unsigned long long)wg * 256ULL + (unsigned long long)tid;
  lds[tid] = (gid < (unsigned long long)args.n) ? ((const float*)args.inp)[gid] : 0.0f;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  float v = lds[tid ^ 1U];
  if (gid < (unsigned long long)args.n) {
    ((float*)args.out)[gid] = v;
  }
}
"""


@pytest.fixture(scope="module")
def _comgr() -> None:
    try:
        lint_hip_kernel(
            'extern "C" __attribute__((global)) void nop(unsigned int x) { (void)x; }',
            include_isa=False,
        )
    except Exception as error:  # noqa: BLE001 - skip only if COMGR/device-libs are absent
        pytest.skip(f"COMGR cannot compile gfx1200 kernels here: {error}")


def test_decode_rsrc1_registers_wave32_and_wave64() -> None:
    assert decode_rsrc1_registers(0xC00F0000, wave32=True) == (0, 0, 8)
    assert decode_rsrc1_registers(0xC00F0001, wave32=True) == (1, 0, 16)
    assert decode_rsrc1_registers(0xC00F001B, wave32=True) == (27, 0, 224)
    assert decode_rsrc1_registers(0xC00F0001, wave32=False) == (1, 0, 8)
    with pytest.raises(ValueError, match="unsigned 32-bit"):
        decode_rsrc1_registers(-1)
    bad_bool: int = True
    with pytest.raises(ValueError, match="unsigned 32-bit"):
        decode_rsrc1_registers(bad_bool)


@pytest.mark.usefixtures("_comgr")
def test_lint_valid_lds_kernel_reports_registers_lds_and_isa() -> None:
    report = lint_hip_kernel(_VALID_LDS_KERNEL)
    assert report.kernel_name == "valid_lds_scan"
    assert report.arch == "gfx1200"
    assert report.wave32 is True
    assert report.private_segment_bytes == 0
    assert report.enable_private_segment_sgpr == 0
    assert report.enable_dispatch_ptr == 0
    assert report.vgpr_spill_count == 0
    assert report.sgpr_spill_count == 0
    assert report.kernarg_bytes == 24
    assert report.kernarg_bytes <= DEFAULT_MAX_KERNARG_BYTES
    assert report.image_bytes <= DEFAULT_MAX_IMAGE_BYTES
    assert report.lds_bytes == 1024
    assert report.lds_bytes <= DEFAULT_MAX_LDS_BYTES
    assert report.lds_workgroups_per_cu == 64
    assert 1 <= report.vgpr_count <= report.allocated_vgprs
    assert report.sgpr_count >= 2
    assert 1 <= report.waves_per_simd <= 16
    assert "s_barrier" in report.isa_text
    assert "ds_" in report.isa_text
    assert any(op in report.isa_text for op in ("global_", "flat_"))
    summary = report.summary_line()
    assert "valid_lds_scan (gfx1200)" in summary
    assert "spills=0" in summary


@pytest.mark.usefixtures("_comgr")
@pytest.mark.parametrize(
    ("bad_source", "expected_flag"),
    [
        (
            r"""
            extern "C" __attribute__((global)) void bad_sign(int* out) {
              int tid = __builtin_amdgcn_workitem_id_x();
              out[tid] = 0;
            }
            """,
            "-Wsign-conversion",
        ),
        (
            r"""
            extern "C" __attribute__((global)) void bad_narrow(int* out, long long x) {
              unsigned int tid = __builtin_amdgcn_workitem_id_x();
              int narrowed = x;
              out[tid] = narrowed;
            }
            """,
            "-Wshorten-64-to-32",
        ),
        (
            r"""
            extern "C" __attribute__((global)) void bad_shadow(unsigned int* out, unsigned int x) {
              unsigned int tid = __builtin_amdgcn_workitem_id_x();
              if (tid < 4U) {
                unsigned int x = tid + 1U;
                out[tid] = x;
              } else {
                out[tid] = x;
              }
            }
            """,
            "-Wshadow",
        ),
        (
            r"""
            #if CHESTNUT_UNDEFINED_MACRO
            #endif
            extern "C" __attribute__((global)) void bad_undef(unsigned int* out) {
              out[__builtin_amdgcn_workitem_id_x()] = 1U;
            }
            """,
            "-Wundef",
        ),
        (
            r"""
            extern "C" __attribute__((global))
            void bad_shift(unsigned long long* out, unsigned long long x) {
              out[__builtin_amdgcn_workitem_id_x()] = x << 64;
            }
            """,
            "-Wshift-count-overflow",
        ),
        (
            r"""
            extern "C" __attribute__((global)) void bad_cast_qual(const float* inp) {
              ((float*)inp)[__builtin_amdgcn_workitem_id_x()] = 0.0f;
            }
            """,
            "-Wcast-qual",
        ),
        (
            r"""
            extern "C" __attribute__((global)) void bad_double_promo(float* out, float x) {
              out[__builtin_amdgcn_workitem_id_x()] = (float)(x + 1.0);
            }
            """,
            "-Wdouble-promotion",
        ),
    ],
)
def test_lint_rejects_c_ub_and_conversion_warnings_as_errors(
    bad_source: str, expected_flag: str
) -> None:
    assert "-Wcast-qual" in STRICT_HIP_WARNING_FLAGS
    assert "-Wdouble-promotion" in STRICT_HIP_WARNING_FLAGS
    with pytest.raises(CompileError, match=expected_flag):
        lint_hip_kernel(bad_source, include_isa=False)


@pytest.mark.usefixtures("_comgr")
def test_lint_rejects_scratch_spills_oversized_kernarg_and_lds() -> None:
    scratch_source = r"""
    extern "C" __attribute__((global)) void spill_kernel(float* out, unsigned int idx) {
      volatile float local_arr[256];
      for (unsigned int i = 0U; i < 256U; ++i) local_arr[i] = (float)i;
      out[__builtin_amdgcn_workitem_id_x()] = local_arr[idx & 255U];
    }
    """
    with pytest.raises(KernelLintError, match="scratch/register spill"):
        lint_hip_kernel(scratch_source, include_isa=False)

    big_kernarg_source = r"""
    struct TooBig {
      unsigned long long words[33];
    };
    extern "C" __attribute__((global)) void big_args(TooBig args) {
      ((unsigned long long*)args.words[0])[0] = args.words[32];
    }
    """
    with pytest.raises(KernelLintError, match="kernarg_segment_size"):
        lint_hip_kernel(big_kernarg_source, include_isa=False)

    lds_20k_source = r"""
    extern "C" __attribute__((global, amdgpu_flat_work_group_size(256, 256)))
    void big_lds(float* out) {
      __attribute__((shared, aligned(16))) float lds[5120];
      unsigned int tid = __builtin_amdgcn_workitem_id_x();
      lds[tid] = (float)tid;
      __builtin_amdgcn_s_barrier();
      out[tid] = lds[tid ^ 1U];
    }
    """
    with pytest.raises(KernelLintError, match="group_segment_size"):
        lint_hip_kernel(lds_20k_source, include_isa=False)

    report = lint_hip_kernel(lds_20k_source, max_lds_bytes=24576, include_isa=False)
    assert report.lds_bytes == 20480
    assert report.lds_workgroups_per_cu == 3


def test_audit_kernel_image_synthetic_invariant_checks() -> None:
    base = AmdKernelImage(
        image=b"\x00" * 512,
        descriptor_offset=0,
        entry_point=256,
        rsrc1=0xC00F0001,
        rsrc2=0x84,
        rsrc3=0x10,
        wave32=True,
        private_segment_size=0,
        group_segment_size=0,
        kernarg_segment_size=32,
        enable_dispatch_ptr=0,
        enable_private_segment_sgpr=0,
        kernel_code_properties=(
            KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32
            | KernelCodeProperties.ENABLE_SGPR_KERNARG_SEGMENT_PTR
        ),
    )
    ok = audit_kernel_image(base, kernel_name="synthetic")
    assert ok.lds_workgroups_per_cu is None
    assert ok.allocated_vgprs == 16

    with pytest.raises(KernelLintError, match="aligned to 256"):
        audit_kernel_image(replace(base, entry_point=64))
    with pytest.raises(KernelLintError, match="Wave32"):
        audit_kernel_image(replace(base, wave32=False))
    with pytest.raises(KernelLintError, match="dispatch pointer"):
        audit_kernel_image(replace(base, enable_dispatch_ptr=2))
    with pytest.raises(KernelLintError, match="SCRATCH_EN"):
        audit_kernel_image(replace(base, rsrc2=0x84 | RSRC2_SCRATCH_EN))
    with pytest.raises(KernelLintError, match="TRAP_PRESENT"):
        audit_kernel_image(replace(base, rsrc2=0x84 | RSRC2_TRAP_PRESENT))
    with pytest.raises(KernelLintError, match="USER_SGPR"):
        audit_kernel_image(replace(base, rsrc2=0x80 | (4 << 1)))
    with pytest.raises(KernelLintError, match="USER_SGPR"):
        audit_kernel_image(replace(base, rsrc2=0x80 | (1 << 1)))
    with pytest.raises(KernelLintError, match="ENABLE_SGPR_KERNARG_SEGMENT_PTR"):
        audit_kernel_image(
            replace(base, kernel_code_properties=KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32)
        )
    with pytest.raises(KernelLintError, match="ENABLE_SGPR_QUEUE_PTR"):
        audit_kernel_image(
            replace(
                base,
                kernel_code_properties=(
                    KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32
                    | KernelCodeProperties.ENABLE_SGPR_QUEUE_PTR
                ),
            )
        )
    with pytest.raises(KernelLintError, match="ENABLE_SGPR_DISPATCH_ID"):
        audit_kernel_image(
            replace(
                base,
                kernel_code_properties=(
                    KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32
                    | KernelCodeProperties.ENABLE_SGPR_DISPATCH_ID
                ),
            )
        )
    with pytest.raises(KernelLintError, match="ENABLE_SGPR_FLAT_SCRATCH_INIT"):
        audit_kernel_image(
            replace(
                base,
                kernel_code_properties=(
                    KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32
                    | KernelCodeProperties.ENABLE_SGPR_FLAT_SCRATCH_INIT
                ),
            )
        )
    with pytest.raises(KernelLintError, match="ENABLE_SGPR_PRIVATE_SEGMENT_SIZE"):
        audit_kernel_image(
            replace(
                base,
                kernel_code_properties=(
                    KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32
                    | KernelCodeProperties.ENABLE_SGPR_PRIVATE_SEGMENT_SIZE
                ),
            )
        )
    with pytest.raises(KernelLintError, match="USES_DYNAMIC_STACK"):
        audit_kernel_image(
            replace(
                base,
                kernel_code_properties=(
                    KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32
                    | KernelCodeProperties.USES_DYNAMIC_STACK
                ),
            )
        )
    with pytest.raises(KernelLintError, match="slot limit"):
        audit_kernel_image(replace(base, image=b"\x00" * (DEFAULT_MAX_IMAGE_BYTES + 4)))
    with pytest.raises(ValueError, match="max_lds_bytes"):
        audit_kernel_image(base, max_lds_bytes=HARD_MAX_LDS_BYTES + 1)


def test_audit_kernel_image_multi_kernel_yaml_metadata_selects_matching_entry() -> None:
    base = AmdKernelImage(
        image=b"\x00" * 512,
        descriptor_offset=0,
        entry_point=0,
        rsrc1=0xC00F0005,
        rsrc2=0x84,
        rsrc3=0x10,
        wave32=True,
        private_segment_size=0,
        group_segment_size=0,
        kernarg_segment_size=16,
        enable_dispatch_ptr=0,
        enable_private_segment_sgpr=0,
        kernel_code_properties=(
            KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32
            | KernelCodeProperties.ENABLE_SGPR_KERNARG_SEGMENT_PTR
        ),
    )
    multi_isa = """
\t.amdhsa_kernel clean_first
\t.end_amdhsa_kernel
; Occupancy: 16
\t.amdhsa_kernel heavy_second
\t.end_amdhsa_kernel
; Occupancy: 8
\t.amdhsa_kernel spilling_third
\t.end_amdhsa_kernel
; Occupancy: 4
\t.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
      - .offset: 0
        .size: 8
    .name: clean_first
    .sgpr_count: 4
    .sgpr_spill_count: 0
    .vgpr_count: 6
    .vgpr_spill_count: 0
  - .args:
      - .offset: 0
        .size: 16
    .name: heavy_second
    .sgpr_count: 18
    .sgpr_spill_count: 0
    .vgpr_count: 42
    .vgpr_spill_count: 0
  - .args:
      - .offset: 0
        .size: 16
    .name: spilling_third
    .sgpr_count: 12
    .sgpr_spill_count: 0
    .vgpr_count: 48
    .vgpr_spill_count: 3
amdhsa.target: amdgcn-amd-amdhsa--gfx1200
...
\t.end_amdgpu_metadata
"""
    with pytest.raises(KernelLintError, match="multiple kernels"):
        audit_kernel_image(base, isa_text=multi_isa)
    with pytest.raises(KernelLintError, match="not found in AMDHSA metadata"):
        audit_kernel_image(base, kernel_name="unknown_kern", isa_text=multi_isa)

    first = audit_kernel_image(base, kernel_name="clean_first", isa_text=multi_isa)
    assert first.vgpr_count == 6
    assert first.sgpr_count == 4
    assert first.waves_per_simd == 16

    second = audit_kernel_image(base, kernel_name="heavy_second", isa_text=multi_isa)
    assert second.vgpr_count == 42
    assert second.sgpr_count == 18
    assert second.waves_per_simd == 8

    with pytest.raises(KernelLintError, match="vgpr_spills=3"):
        audit_kernel_image(base, kernel_name="spilling_third", isa_text=multi_isa)


@pytest.mark.usefixtures("_comgr")
def test_lint_rejects_comgr_system_sgprs_and_accepts_zero_arg_and_multi_kernel_tus() -> None:
    queue_ptr_src = r"""
    extern "C" __attribute__((global)) void use_qptr(unsigned long long* out) {
      out[0] = (unsigned long long)__builtin_amdgcn_queue_ptr();
    }
    """
    with pytest.raises(KernelLintError, match="ENABLE_SGPR_QUEUE_PTR"):
        lint_hip_kernel(queue_ptr_src, max_kernarg_bytes=512, include_isa=False)

    dispatch_ptr_src = r"""
    extern "C" __attribute__((global)) void use_dptr(unsigned long long* out) {
      out[0] = (unsigned long long)__builtin_amdgcn_dispatch_ptr();
    }
    """
    with pytest.raises(KernelLintError, match="dispatch pointer"):
        lint_hip_kernel(dispatch_ptr_src, max_kernarg_bytes=512, include_isa=False)

    zero_arg_report = lint_hip_kernel(
        'extern "C" __attribute__((global)) void zero_args() { __builtin_amdgcn_s_barrier(); }'
    )
    assert zero_arg_report.kernarg_bytes == 0
    assert zero_arg_report.image.user_sgpr_count == 0
    assert zero_arg_report.image.entry_point % 256 == 0

    multi_tu = r"""
    extern "C" __attribute__((global, amdgpu_flat_work_group_size(64, 64)))
    void tiny_scale(float* out, float alpha) {
      unsigned int tid = __builtin_amdgcn_workitem_id_x();
      out[tid] = alpha;
    }

    extern "C" __attribute__((global, amdgpu_flat_work_group_size(256, 256)))
    void lds_swap(double* out, double x, double y, unsigned int n) {
      __attribute__((shared, aligned(16))) double lds[256];
      unsigned int tid = __builtin_amdgcn_workitem_id_x();
      lds[tid] = x * y;
      __builtin_amdgcn_s_barrier();
      if (tid < n) out[tid] = lds[tid ^ 1U];
    }

    extern "C" __attribute__((global))
    void bad_spiller(float* out, unsigned int idx) {
      volatile float scratch[128];
      for (unsigned int i = 0U; i < 128U; ++i) scratch[i] = (float)i;
      out[__builtin_amdgcn_workitem_id_x()] = scratch[idx & 127U];
    }
    """
    with pytest.raises(HsacoError, match="multiple kernels"):
        lint_hip_kernel(multi_tu)
    with pytest.raises(HsacoError, match=r"'nonexistent\.kd' not found"):
        lint_hip_kernel(multi_tu, kernel_name="nonexistent")
    with pytest.raises(HsacoError, match="non-empty string"):
        lint_hip_kernel(
            'extern "C" __attribute__((global)) void zero_args() {}',
            kernel_name="   ",
        )

    tiny_report = lint_hip_kernel(multi_tu, kernel_name="tiny_scale")
    lds_report = lint_hip_kernel(multi_tu, kernel_name="lds_swap")
    assert tiny_report.kernel_name == "tiny_scale"
    assert tiny_report.lds_bytes == 0
    assert tiny_report.kernarg_bytes == 12
    assert lds_report.kernel_name == "lds_swap"
    assert lds_report.lds_bytes == 2048
    assert lds_report.kernarg_bytes == 28
    assert lds_report.sgpr_count != tiny_report.sgpr_count
    assert tiny_report.image.entry_point != lds_report.image.entry_point

    with pytest.raises(KernelLintError, match="scratch/register spill"):
        lint_hip_kernel(multi_tu, kernel_name="bad_spiller")


def test_default_max_image_bytes_is_128_kib_and_limits_allow_unbounded_graphs() -> None:
    assert DEFAULT_MAX_IMAGE_BYTES == 131072
    base = AmdKernelImage(
        image=b"\x00" * (200 * 1024),
        descriptor_offset=0,
        entry_point=0,
        rsrc1=0xC00F0001,
        rsrc2=0x84,
        rsrc3=0x10,
        wave32=True,
        private_segment_size=0,
        group_segment_size=0,
        kernarg_segment_size=16,
        enable_dispatch_ptr=0,
        enable_private_segment_sgpr=0,
        kernel_code_properties=(
            KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32
            | KernelCodeProperties.ENABLE_SGPR_KERNARG_SEGMENT_PTR
        ),
    )
    with pytest.raises(KernelLintError, match="slot limit"):
        audit_kernel_image(base, kernel_name="mega")

    bounded = audit_kernel_image(base, kernel_name="mega", max_image_bytes=262144)
    assert bounded.image_bytes == 200 * 1024
    unbounded = audit_kernel_image(base, kernel_name="mega", max_image_bytes=None)
    assert unbounded.image_bytes == 200 * 1024

    for invalid_limit in (0, -4, True):
        with pytest.raises(ValueError, match="max_image_bytes"):
            audit_kernel_image(base, max_image_bytes=invalid_limit)

    with pytest.raises(KernelLintError, match="TIDIG_COMP_CNT=3"):
        audit_kernel_image(
            replace(base, image=b"\x00" * 512, rsrc2=0x84 | (3 << 11)),
            kernel_name="bad_tidig",
        )


@pytest.mark.usefixtures("_comgr")
def test_lint_3d_1024_thread_lds_kernel_enables_tgid_xyz_and_tidig_comp_cnt_2() -> None:
    source = r"""
    struct Grid3DArgs {
      float* out;
      const float* inp;
      unsigned int nx;
      unsigned int ny;
      unsigned int nz;
      unsigned int pad;
    };

    extern "C" __attribute__((global, amdgpu_flat_work_group_size(1024, 1024)))
    void stencil_3d_1024(Grid3DArgs args) {
      __attribute__((shared, aligned(16))) float tile[1024];
      const unsigned int lx = __builtin_amdgcn_workitem_id_x();
      const unsigned int ly = __builtin_amdgcn_workitem_id_y();
      const unsigned int lz = __builtin_amdgcn_workitem_id_z();
      const unsigned int wx = __builtin_amdgcn_workgroup_id_x();
      const unsigned int wy = __builtin_amdgcn_workgroup_id_y();
      const unsigned int wz = __builtin_amdgcn_workgroup_id_z();
      const unsigned int flat_tid = (lz * 16U + ly) * 32U + lx;
      const unsigned int gx = wx * 32U + lx;
      const unsigned int gy = wy * 16U + ly;
      const unsigned int gz = wz * 2U + lz;
      const unsigned int idx = (gz * args.ny + gy) * args.nx + gx;
      const bool in_bounds = (gx < args.nx) && (gy < args.ny) && (gz < args.nz);
      tile[flat_tid] = in_bounds ? args.inp[idx] : 0.0f;
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
      __builtin_amdgcn_s_barrier();
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
      const float neighbor = tile[flat_tid ^ 1U];
      if (in_bounds) {
        args.out[idx] = tile[flat_tid] + neighbor;
      }
    }
    """
    report = lint_hip_kernel(source)
    assert report.kernel_name == "stencil_3d_1024"
    assert report.wave32 is True
    assert report.vgpr_spill_count == 0
    assert report.sgpr_spill_count == 0
    assert report.lds_bytes == 4096
    assert report.image.max_flat_workgroup_size == 1024
    assert not report.image.has_hidden_kernargs
    assert ((report.rsrc2 >> 7) & 0x7) == 0x7
    assert ((report.rsrc2 >> 11) & 0x3) == 2


def _large_nop_kernel_source(nop_count: int) -> str:
    return f"""
    extern "C" __attribute__((global, amdgpu_flat_work_group_size(256, 256)))
    void large_megakernel(float* out, float scale, unsigned int n) {{
      const unsigned int tid = __builtin_amdgcn_workitem_id_x();
      float v = scale + (float)tid;
      __asm__ volatile(".rept {nop_count}\\n\\tv_nop\\n\\t.endr" : "+v"(v));
      if (tid < n) {{
        out[tid] = v;
      }}
    }}
    """


@pytest.mark.usefixtures("_comgr")
def test_lint_large_64kib_and_150kib_kernels_with_bounded_and_unbounded_limits() -> None:
    medium = lint_hip_kernel(_large_nop_kernel_source(16000), include_isa=False)
    assert 32768 < medium.image_bytes <= DEFAULT_MAX_IMAGE_BYTES
    assert medium.vgpr_spill_count == 0
    assert medium.sgpr_spill_count == 0

    mega_source = _large_nop_kernel_source(38000)
    with pytest.raises(KernelLintError, match="slot limit"):
        lint_hip_kernel(mega_source, include_isa=False)

    explicit_256k = lint_hip_kernel(mega_source, max_image_bytes=262144, include_isa=False)
    assert explicit_256k.image_bytes > DEFAULT_MAX_IMAGE_BYTES
    unbounded = lint_hip_kernel(mega_source, max_image_bytes=None, include_isa=False)
    assert unbounded.image_bytes == explicit_256k.image_bytes
