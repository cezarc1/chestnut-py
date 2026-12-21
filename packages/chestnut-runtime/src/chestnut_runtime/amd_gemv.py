import functools
import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING

from chestnut_runtime.amd_compiler import comgr_version, compile_hip, load_hsaco
from chestnut_runtime.amd_matmul import wmma_dtype_defines
from chestnut_runtime.amd_queue import _U32_MAX
from chestnut_runtime.amd_vector import AmdElementwiseDType, _validate_buffer_range

if TYPE_CHECKING:
    from chestnut_runtime.amd_compiler import AmdKernelImage

# One 32-lane wave per row and 32 rows per work group. On the RX 9060 this streamed weights
# 1-3% faster than 8 or 16 rows per group, and all three reach about 215 GB/s.
GEMV_ROWS_PER_GROUP = 32
GEMV_LOCAL_THREADS = 32 * GEMV_ROWS_PER_GROUP
# The FP32 copy of x lives in LDS: 8192 values are 32 KiB. That covers the decoder's 6144 with
# room to spare and leaves half of a work group's 64 KiB for a fused kernel's own scratch.
# Measured: halving it to 4096 did not change the speed, so the size costs nothing.
GEMV_MAX_K = 8192
GEMV_LDS_BYTES = 4 * GEMV_MAX_K

_KERNARG_FORMAT = "<3Q2I"
GEMV_KERNARG_SIZE = struct.calcsize(_KERNARG_FORMAT)

_OPERAND_SIZE = 2


@dataclass(frozen=True, slots=True)
class AmdGemvSpec:
    """``y[n] = sum_k w[n, k] * x[k]`` on contiguous buffers, accumulated in FP32."""

    dtype: AmdElementwiseDType
    n: int
    k: int
    w_va: int
    x_va: int
    y_va: int
    out_dtype: AmdElementwiseDType | None = None


def gemv_output_dtype(spec: AmdGemvSpec) -> AmdElementwiseDType:
    return spec.dtype if spec.out_dtype is None else spec.out_dtype


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _rounding_type(dtype: AmdElementwiseDType, out_dtype: AmdElementwiseDType | None) -> str:
    """Check the dtypes; return the C type that rounds an FP32 to the operand dtype."""
    if not isinstance(dtype, AmdElementwiseDType) or (defines := wmma_dtype_defines(dtype)) is None:
        msg = f"GEMV dtype must be BF16 or FP16, got {dtype!r}"
        raise ValueError(msg)
    if out_dtype is not None and out_dtype not in {dtype, AmdElementwiseDType.FP32}:
        msg = f"GEMV output dtype must be {dtype.name} or FP32, got {out_dtype!r}"
        raise ValueError(msg)
    return defines.rounding_type


def _groups(spec: AmdGemvSpec) -> int:
    return -(-spec.n // GEMV_ROWS_PER_GROUP)


def validate_gemv_spec(spec: AmdGemvSpec) -> tuple[tuple[int, int], ...]:
    """Check ``spec`` against the kernel's contract; return the ``w``, ``x`` and ``y`` spans."""
    _rounding_type(spec.dtype, spec.out_dtype)
    if not _is_int(spec.n) or not 0 < spec.n <= _U32_MAX:
        msg = f"GEMV n must be a positive u32 value, got {spec.n!r}"
        raise ValueError(msg)
    if not _is_int(spec.k) or not 0 < spec.k <= GEMV_MAX_K:
        msg = (
            f"GEMV k must be in [1, GEMV_MAX_K={GEMV_MAX_K}], the FP32 copy of x the kernel "
            f"stages in LDS, got {spec.k!r}"
        )
        raise ValueError(msg)
    groups = _groups(spec)
    if groups * GEMV_LOCAL_THREADS > _U32_MAX:
        msg = f"GEMV needs {groups} work groups; one dispatch counts at most u32 threads"
        raise ValueError(msg)
    out_size = gemv_output_dtype(spec).element_size
    _validate_buffer_range("GEMV w", spec.w_va, spec.n * spec.k, _OPERAND_SIZE)
    _validate_buffer_range("GEMV x", spec.x_va, spec.k, _OPERAND_SIZE)
    _validate_buffer_range("GEMV y", spec.y_va, spec.n, out_size)
    spans = (
        (spec.w_va, spec.n * spec.k * _OPERAND_SIZE),
        (spec.x_va, spec.k * _OPERAND_SIZE),
        (spec.y_va, spec.n * out_size),
    )
    y_va, y_bytes = spans[2]
    for name, (va, nbytes) in zip(("w", "x"), spans[:2], strict=True):
        if va < y_va + y_bytes and y_va < va + nbytes:
            msg = f"GEMV output overlaps input {name}"
            raise ValueError(msg)
    return spans


def gemv_kernargs(kernel: "AmdKernelImage", spec: AmdGemvSpec) -> bytes:
    if kernel.kernarg_segment_size < GEMV_KERNARG_SIZE:
        msg = (
            f"GEMV kernel kernarg segment {kernel.kernarg_segment_size} is smaller "
            f"than {GEMV_KERNARG_SIZE}"
        )
        raise ValueError(msg)
    return struct.pack(_KERNARG_FORMAT, spec.w_va, spec.x_va, spec.y_va, spec.n, spec.k).ljust(
        kernel.kernarg_segment_size, b"\0"
    )


def gemv_launch(spec: AmdGemvSpec) -> tuple[int, int]:
    """Return ``(global_threads, local_threads)``: one wave per row, rounded up to groups."""
    return _groups(spec) * GEMV_LOCAL_THREADS, GEMV_LOCAL_THREADS


_BLOCK_BODY = r"""
// One-row GEMV block: the dot product of weight rows with one activation vector x, which
// the work group first stages in LDS as FP32. A kernel built on it:
//   1. defines GEMV_W_BF16 (1: BF16 weights, 0: FP16) before this block;
//   2. declares `__attribute__((shared, aligned(16))) float xs[GEMV_MAX_K];`, fills xs[0..k)
//      with all GEMV_THREADS threads (gemv_stage_operand for a plain 16-bit x, or its own
//      code, for example an FP32 vector times an RMSNorm scale), then calls chestnut_sync_wg();
//   3. in each wave, calls gemv_row_dot for the wave's row (gemv_wave_row) with all 32 lanes,
//      and post-processes the FP32 dot it returns (every lane gets the same value) before one
//      lane stores it.
// The work group is GEMV_THREADS threads: GEMV_ROWS waves, one row each.
#include "chestnut_common.hip.h"

#define GEMV_ROWS (GEMV_THREADS / 32u)
#define GEMV_UNROLL 4u
#define GEMV_GLOBAL __attribute__((address_space(1)))
// `unused`: a kernel built on the block may leave any helper uncalled.
#define GEMV_INLINE static __attribute__((device, always_inline, unused)) inline

typedef unsigned int gemv_u32;
typedef unsigned short gemv_u16;
typedef gemv_u32 gemv_u32x4 __attribute__((ext_vector_type(4)));
typedef float gemv_f32x4 __attribute__((ext_vector_type(4)));

// The 16-bit element in the low half of `bits` as FP32 (exact): BF16 is the top half of an
// FP32, FP16 converts natively.
GEMV_INLINE float gemv_low(gemv_u32 bits) {
#if GEMV_W_BF16
  return __builtin_bit_cast(float, bits << 16);
#else
  return (float)__builtin_bit_cast(_Float16, (gemv_u16)bits);
#endif
}

GEMV_INLINE float gemv_high(gemv_u32 bits) {
#if GEMV_W_BF16
  return __builtin_bit_cast(float, bits & 0xFFFF0000u);
#else
  return (float)__builtin_bit_cast(_Float16, (gemv_u16)(bits >> 16));
#endif
}

// xs[i] = x[i] for i < k, spread over the group's threads. Sync the group before reading xs.
GEMV_INLINE void gemv_stage_operand(float* xs, const GEMV_GLOBAL gemv_u16* x, gemv_u32 k) {
  for (gemv_u32 i = __builtin_amdgcn_workitem_id_x(); i < k; i += GEMV_THREADS)
    xs[i] = gemv_low(x[i]);
}

// The row this wave owns: work group g covers rows GEMV_ROWS * g .. GEMV_ROWS * g + 31.
GEMV_INLINE gemv_u32 gemv_wave_row() {
  return __builtin_amdgcn_workgroup_id_x() * GEMV_ROWS + (__builtin_amdgcn_workitem_id_x() >> 5);
}

GEMV_INLINE gemv_u32 gemv_lane() { return __builtin_amdgcn_mbcnt_lo(~0u, 0u); }

// Sum over the wave's 32 lanes by butterfly exchange. Each step adds the same two values in
// every lane pair, and FP32 addition commutes, so every lane ends with the same bits.
GEMV_INLINE float gemv_wave_sum(float v) {
  const int lane = (int)gemv_lane();
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const int bits = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((lane ^ offset) << 2, bits));
  }
  return v;
}

// Eight weights (one 16-byte load) times xs[0..8).
GEMV_INLINE float gemv_dot8(gemv_u32x4 w, const float* xs, float acc) {
  const gemv_f32x4 a = *(const gemv_f32x4*)xs, b = *(const gemv_f32x4*)(xs + 4);
  acc = __builtin_fmaf(gemv_low(w.x), a.x, acc);
  acc = __builtin_fmaf(gemv_high(w.x), a.y, acc);
  acc = __builtin_fmaf(gemv_low(w.y), a.z, acc);
  acc = __builtin_fmaf(gemv_high(w.y), a.w, acc);
  acc = __builtin_fmaf(gemv_low(w.z), b.x, acc);
  acc = __builtin_fmaf(gemv_high(w.z), b.y, acc);
  acc = __builtin_fmaf(gemv_low(w.w), b.z, acc);
  return __builtin_fmaf(gemv_high(w.w), b.w, acc);
}

// sum_i row[i] * xs[i] for i < k in FP32. Call with all 32 lanes of a wave and the same row;
// every lane returns the same sum. A 16-byte-aligned row is read eight weights per lane per
// load: one wave load covers 512 contiguous bytes, and GEMV_UNROLL of them are in flight with
// independent accumulators. Weights are read once, so the loads skip the caches
// (nontemporal). Other rows (k not a multiple of 8, or a misaligned w) take one element per
// lane per step.
GEMV_INLINE float gemv_row_dot(const GEMV_GLOBAL gemv_u16* row, gemv_u32 k, const float* xs) {
  const gemv_u32 lane = gemv_lane();
  float acc[GEMV_UNROLL] = {};
  if ((((unsigned long long)row | (2ull * k)) & 15ull) == 0ull) {
    const GEMV_GLOBAL gemv_u32x4* w = (const GEMV_GLOBAL gemv_u32x4*)row;
    const gemv_u32 groups = k >> 3;
    gemv_u32 g = lane;
    for (; g + 32u * (GEMV_UNROLL - 1u) < groups; g += 32u * GEMV_UNROLL) {
      gemv_u32x4 v[GEMV_UNROLL];
#pragma unroll
      for (gemv_u32 u = 0; u < GEMV_UNROLL; u++) v[u] = __builtin_nontemporal_load(w + g + 32u * u);
#pragma unroll
      for (gemv_u32 u = 0; u < GEMV_UNROLL; u++)
        acc[u] = gemv_dot8(v[u], xs + 8u * (g + 32u * u), acc[u]);
    }
    for (; g < groups; g += 32u)
      acc[0] = gemv_dot8(__builtin_nontemporal_load(w + g), xs + 8u * g, acc[0]);
  } else {
    for (gemv_u32 i = lane; i < k; i += 32u)
      acc[0] = __builtin_fmaf(gemv_low(row[i]), xs[i], acc[0]);
  }
  float sum = acc[0];
#pragma unroll
  for (gemv_u32 u = 1; u < GEMV_UNROLL; u++) sum += acc[u];
  return gemv_wave_sum(sum);
}
"""

GEMV_BLOCK_SOURCE = (
    f"#define GEMV_THREADS {GEMV_LOCAL_THREADS}u\n#define GEMV_MAX_K {GEMV_MAX_K}u\n" + _BLOCK_BODY
)

_ENTRY_SOURCE = r"""
struct ChestnutGemvArgs {
  unsigned long long w, x, y;
  gemv_u32 n, k;
};

extern "C" __attribute__((global, amdgpu_flat_work_group_size(GEMV_THREADS, GEMV_THREADS)))
void gemv(ChestnutGemvArgs args) {
  __attribute__((shared, aligned(16))) float xs[GEMV_MAX_K];
  gemv_stage_operand(xs, (const GEMV_GLOBAL gemv_u16*)args.x, args.k);
  chestnut_sync_wg();
  const gemv_u32 row = gemv_wave_row();
  if (row >= args.n) return;
  const GEMV_GLOBAL gemv_u16* w = (const GEMV_GLOBAL gemv_u16*)args.w;
  const float dot = gemv_row_dot(w + (unsigned long long)row * args.k, args.k, xs);
  if (gemv_lane() == 0u) {
#if OUT_F32
    ((GEMV_GLOBAL float*)args.y)[row] = dot;
#else
    // One rounding of the FP32 sum, to nearest even, like the WMMA matmul's outputs.
    ((GEMV_GLOBAL gemv_u16*)args.y)[row] = __builtin_bit_cast(gemv_u16, (CHESTNUT_ROUND)dot);
#endif
  }
}
"""


def gemv_kernel_source(
    dtype: AmdElementwiseDType, out_dtype: AmdElementwiseDType | None = None
) -> str:
    """Return the plain kernel: ``GEMV_BLOCK_SOURCE`` plus an entry that stores each dot."""
    rounding_type = _rounding_type(dtype, out_dtype)
    return (
        f"#define GEMV_W_BF16 {int(dtype is AmdElementwiseDType.BF16)}\n"
        f"#define CHESTNUT_ROUND {rounding_type}\n"
        f"#define OUT_F32 {int(out_dtype is AmdElementwiseDType.FP32)}\n"
        + GEMV_BLOCK_SOURCE
        + _ENTRY_SOURCE
    )


@functools.lru_cache(maxsize=8)
def _compile_gemv_kernel(
    dtype: AmdElementwiseDType,
    out_dtype: AmdElementwiseDType,
    arch: str,
    _comgr_version: tuple[int, int],
) -> "AmdKernelImage":
    return load_hsaco(compile_hip(gemv_kernel_source(dtype, out_dtype), arch=arch))


def gemv_kernel(
    dtype: AmdElementwiseDType,
    *,
    out_dtype: AmdElementwiseDType | None = None,
    arch: str = "gfx1200",
) -> "AmdKernelImage":
    out = dtype if out_dtype is None else out_dtype
    return _compile_gemv_kernel(dtype, out, arch, comgr_version())
