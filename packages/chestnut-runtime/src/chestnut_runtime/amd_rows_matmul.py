import functools
import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING

from chestnut_runtime.amd_compiler import comgr_version, compile_hip, load_hsaco
from chestnut_runtime.amd_matmul import wmma_dtype_defines
from chestnut_runtime.amd_vector import AmdElementwiseDType, _validate_buffer_range

if TYPE_CHECKING:
    from chestnut_runtime.amd_compiler import AmdKernelImage

ROWS_MATMUL_MIN_M = 2
ROWS_MATMUL_MAX_M = 32
# One work group per 16 weight rows: the n side of one 16x16x16 matrix instruction.
ROWS_MATMUL_TILE_N = 16
# The group's 32 waves split k between them, one 16-value step of k at a time, and add
# their partial sums in LDS at the end. On the RX 9060 a decode step's 197 weight multiplies
# read 3.44 GB at 205 GB/s of GPU time at 16 rows and 198 GB/s at 32 rows
# (`gpu.weights_only_gb_per_s` in artifacts/v0.2/decoder-step-streams{16,32}-trace.json).
# 8 or 16 waves, or two or more steps per load batch, read the weights more slowly when the
# kernel was tuned (no committed record holds that comparison).
ROWS_MATMUL_WAVES = 32
ROWS_MATMUL_LOCAL_THREADS = 32 * ROWS_MATMUL_WAVES
# Every wave's partial 16x16 product, FP32: the group adds them one output tile at a time.
ROWS_MATMUL_LDS_BYTES = ROWS_MATMUL_WAVES * 16 * ROWS_MATMUL_TILE_N * 4
# Element indices along k are u32 and run at most one step past k.
ROWS_MATMUL_MAX_K = (1 << 31) - 1

_KERNARG_FORMAT = "<3Q4I"
ROWS_MATMUL_KERNARG_SIZE = struct.calcsize(_KERNARG_FORMAT)

_OPERAND_SIZE = 2
_U32_MAX = 0xFFFFFFFF


@dataclass(frozen=True, slots=True)
class AmdRowsMatmulSpec:
    """``y[m, n] = sum_k x[m, k] * w[n, k]`` on contiguous row-major buffers, FP32 sums."""

    dtype: AmdElementwiseDType
    m: int
    n: int
    k: int
    x_va: int
    w_va: int
    y_va: int
    out_dtype: AmdElementwiseDType | None = None


def rows_matmul_output_dtype(spec: AmdRowsMatmulSpec) -> AmdElementwiseDType:
    return spec.dtype if spec.out_dtype is None else spec.out_dtype


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _rounding_type(dtype: AmdElementwiseDType, out_dtype: AmdElementwiseDType | None) -> str:
    """Check the dtypes; return the C type that rounds an FP32 to the operand dtype."""
    if not isinstance(dtype, AmdElementwiseDType) or (defines := wmma_dtype_defines(dtype)) is None:
        msg = f"rows matmul dtype must be BF16 or FP16, got {dtype!r}"
        raise ValueError(msg)
    if out_dtype is not None and out_dtype not in {dtype, AmdElementwiseDType.FP32}:
        msg = f"rows matmul output dtype must be {dtype.name} or FP32, got {out_dtype!r}"
        raise ValueError(msg)
    return defines.rounding_type


def _groups(spec: AmdRowsMatmulSpec) -> int:
    return -(-spec.n // ROWS_MATMUL_TILE_N)


def validate_rows_matmul_spec(spec: AmdRowsMatmulSpec) -> tuple[tuple[int, int], ...]:
    """Check ``spec`` against the kernel's contract; return the ``x``, ``w`` and ``y`` spans."""
    _rounding_type(spec.dtype, spec.out_dtype)
    if not _is_int(spec.m) or not ROWS_MATMUL_MIN_M <= spec.m <= ROWS_MATMUL_MAX_M:
        msg = f"rows matmul m must be in [{ROWS_MATMUL_MIN_M}, {ROWS_MATMUL_MAX_M}], got {spec.m!r}"
        raise ValueError(msg)
    if not _is_int(spec.n) or not 0 < spec.n <= _U32_MAX:
        msg = f"rows matmul n must be a positive u32 value, got {spec.n!r}"
        raise ValueError(msg)
    if not _is_int(spec.k) or not 0 < spec.k <= ROWS_MATMUL_MAX_K:
        msg = f"rows matmul k must be in [1, {ROWS_MATMUL_MAX_K}], got {spec.k!r}"
        raise ValueError(msg)
    groups = _groups(spec)
    if groups * ROWS_MATMUL_LOCAL_THREADS > _U32_MAX:
        msg = f"rows matmul needs {groups} work groups; one dispatch counts at most u32 threads"
        raise ValueError(msg)
    out_size = rows_matmul_output_dtype(spec).element_size
    _validate_buffer_range("rows matmul x", spec.x_va, spec.m * spec.k, _OPERAND_SIZE)
    _validate_buffer_range("rows matmul w", spec.w_va, spec.n * spec.k, _OPERAND_SIZE)
    _validate_buffer_range("rows matmul y", spec.y_va, spec.m * spec.n, out_size)
    spans = (
        (spec.x_va, spec.m * spec.k * _OPERAND_SIZE),
        (spec.w_va, spec.n * spec.k * _OPERAND_SIZE),
        (spec.y_va, spec.m * spec.n * out_size),
    )
    y_va, y_bytes = spans[2]
    for name, (va, nbytes) in zip(("x", "w"), spans[:2], strict=True):
        if va < y_va + y_bytes and y_va < va + nbytes:
            msg = f"rows matmul output overlaps input {name}"
            raise ValueError(msg)
    return spans


def rows_matmul_kernargs(kernel: "AmdKernelImage", spec: AmdRowsMatmulSpec) -> bytes:
    if kernel.kernarg_segment_size < ROWS_MATMUL_KERNARG_SIZE:
        msg = (
            f"rows matmul kernel kernarg segment {kernel.kernarg_segment_size} is smaller "
            f"than {ROWS_MATMUL_KERNARG_SIZE}"
        )
        raise ValueError(msg)
    packed = struct.pack(
        _KERNARG_FORMAT, spec.x_va, spec.w_va, spec.y_va, spec.m, spec.n, spec.k, 0
    )
    return packed.ljust(kernel.kernarg_segment_size, b"\0")


def rows_matmul_launch(spec: AmdRowsMatmulSpec) -> tuple[int, int]:
    """Return ``(global_threads, local_threads)``: one group per 16 weight rows."""
    return _groups(spec) * ROWS_MATMUL_LOCAL_THREADS, ROWS_MATMUL_LOCAL_THREADS


_BLOCK_BODY = r"""
// Few-row product block: y[m, n] = sum_k x[m, k] * w[n, k] for 1 to 32 rows of x and
// 16-bit operands, on the 16x16x16 matrix instruction with FP32 accumulators. The block is
// correct for m = 1, which a fused kernel may pass; the public entry point takes 2 to 32
// rows, because one row belongs to the one-row kernel (amd_gemv.py). A work group
// of ROWS_THREADS threads (ROWS_WAVES waves) owns ROWS_TILE_N = 16 weight rows; its waves
// split k into steps of 16 values (step s is wave s % ROWS_WAVES's) and add their partial
// sums in LDS at the end. Each step reads 16 bytes of every weight row per lane pair with a
// nontemporal load (the weights are read once) and the same 16 values of each activation row
// through the caches (every group reads all of x). A kernel built on it:
//   1. defines ROWS_BF16 (1: BF16 operands, 0: FP16) before this block, and is launched with
//      ROWS_THREADS threads per group
//      (`amdgpu_flat_work_group_size(ROWS_THREADS, ROWS_THREADS)`);
//   2. declares `__attribute__((shared, aligned(16))) float scratch[ROWS_SCRATCH_FLOATS];`;
//   3. in every wave: `rows_f32x8 acc[T] = {};` with T = 1 for m <= 16 and 2 for m in
//      17..32, then rows_wave_partial<T, VEC>(acc, x, ldx, m, w, ldw, n_rows, k): x is
//      activation row 0 (row stride ldx elements), w the group's first weight row (stride
//      ldw), n_rows in 1..16 the weight rows that are real, and VEC =
//      rows_vector_ok(x, ldx, w, ldw, k); VEC = true where that is false would read past k
//      and make misaligned 16-byte loads. Nothing at or past k in a row, and no row at or
//      past m or n_rows, is ever read;
//   4. for each output tile t < T, with every thread: chestnut_sync_wg() if t > 0 (the last
//      tile's sums have been read), rows_store_partial(scratch, acc[t]), chestnut_sync_wg();
//      then for idx in [0, 256) spread over the threads, rows_group_sum(scratch, idx) is the
//      FP32 sum for activation row 16 t + rows_element_m(idx) and weight row
//      rows_element_n(idx) of the tile. It post-processes and stores those with a real row
//      and weight row.
// The sums are deterministic: each wave adds its steps in order and rows_group_sum adds the
// waves' partial sums in wave order.
#include "chestnut_common.hip.h"

#define ROWS_THREADS (32u * ROWS_WAVES)
#define ROWS_TILE_N 16u
#define ROWS_SCRATCH_FLOATS (ROWS_WAVES * 256u)
#define ROWS_GLOBAL __attribute__((address_space(1)))
// `unused`: a kernel built on the block may leave any helper uncalled.
#define ROWS_INLINE static __attribute__((device, always_inline, unused)) inline

typedef unsigned int rows_u32;
typedef unsigned short rows_u16;
typedef unsigned long long rows_u64;
typedef rows_u32 rows_u32x4 __attribute__((ext_vector_type(4)));
typedef float rows_f32x8 __attribute__((ext_vector_type(8)));
#if ROWS_BF16
typedef short rows_operand8 __attribute__((ext_vector_type(8)));
#define ROWS_WMMA __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12
#else
typedef _Float16 rows_operand8 __attribute__((ext_vector_type(8)));
#define ROWS_WMMA __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12
#endif

ROWS_INLINE rows_u32 rows_lane() { return __builtin_amdgcn_mbcnt_lo(~0u, 0u); }

// Whether eight values are one load: every row of x and w starts on a 16-byte boundary and
// k is a multiple of 8, so a 16-byte load never straddles k (rows_load8's tail relies on it).
ROWS_INLINE bool rows_vector_ok(const ROWS_GLOBAL rows_u16* x, rows_u32 ldx,
                                const ROWS_GLOBAL rows_u16* w, rows_u32 ldw, rows_u32 k) {
  return (((rows_u64)x | (rows_u64)w | 2ull * ldx | 2ull * ldw | 2ull * k) & 15ull) == 0ull;
}

// row[kc..kc+8) as one 16-byte vector. VEC: one aligned load (nontemporal with STREAM);
// otherwise eight 2-byte loads. TAIL: values at or past k read as zero and are never loaded
// (VEC only when rows_vector_ok, which needs k a multiple of 8: a load is all in or all out).
template <bool VEC, bool TAIL, bool STREAM>
ROWS_INLINE rows_u32x4 rows_load8(const ROWS_GLOBAL rows_u16* row, rows_u32 kc, rows_u32 k) {
  if (VEC) {
    if (TAIL && kc >= k) return (rows_u32x4)(0u);
    const ROWS_GLOBAL rows_u32x4* p = (const ROWS_GLOBAL rows_u32x4*)(row + kc);
    return STREAM ? __builtin_nontemporal_load(p) : *p;
  }
  rows_u32 h[8];
#pragma unroll
  for (rows_u32 i = 0; i < 8u; i++) h[i] = (!TAIL || kc + i < k) ? (rows_u32)row[kc + i] : 0u;
  return (rows_u32x4){h[0] | h[1] << 16, h[2] | h[3] << 16, h[4] | h[5] << 16, h[6] | h[7] << 16};
}

// One step of 16 values of k. Lane (r, g), r = lane % 16 and g = lane / 16, supplies values
// kc .. kc + 7, kc = step start + 8 g, of weight row r and of activation row 16 t + r: the
// matrix instruction's operand layout (as the WMMA matmul's fragments).
template <rows_u32 T, bool VEC, bool TAIL>
ROWS_INLINE void rows_step(rows_f32x8 acc[], const ROWS_GLOBAL rows_u16* const xrow[],
                           const bool x_ok[], const ROWS_GLOBAL rows_u16* wrow, bool w_ok,
                           rows_u32 kc, rows_u32 k) {
  const rows_u32x4 wv = w_ok ? rows_load8<VEC, TAIL, true>(wrow, kc, k) : (rows_u32x4)(0u);
  rows_u32x4 xv[T];
#pragma unroll
  for (rows_u32 t = 0; t < T; t++)
    xv[t] = x_ok[t] ? rows_load8<VEC, TAIL, false>(xrow[t], kc, k) : (rows_u32x4)(0u);
#pragma unroll
  for (rows_u32 t = 0; t < T; t++)
    acc[t] = ROWS_WMMA(__builtin_bit_cast(rows_operand8, xv[t]),
                       __builtin_bit_cast(rows_operand8, wv), acc[t]);
}

// This wave's share of the tile's product: acc[t] += x[16 t .. 16 t + 15] . w[0 .. 15]^T over
// this wave's steps of k. Lane (r, g) then holds, in acc[t][e], activation row 16 t + 8 g + e
// and weight row r. Activation rows at or past m and weight rows at or past n_rows count as
// zero and are never read (their pointers stay on row 0).
template <rows_u32 T, bool VEC>
ROWS_INLINE void rows_wave_partial(rows_f32x8 acc[], const ROWS_GLOBAL rows_u16* x,
                                   rows_u32 ldx, rows_u32 m, const ROWS_GLOBAL rows_u16* w,
                                   rows_u32 ldw, rows_u32 n_rows, rows_u32 k) {
  const rows_u32 lane = rows_lane(), r = lane & 15u, lane_k = 8u * (lane >> 4);
  const rows_u32 wave = __builtin_amdgcn_workitem_id_x() >> 5;
  const bool w_ok = r < n_rows;
  const ROWS_GLOBAL rows_u16* wrow = w + (rows_u64)(w_ok ? r : 0u) * ldw;
  const ROWS_GLOBAL rows_u16* xrow[T];
  bool x_ok[T];
#pragma unroll
  for (rows_u32 t = 0; t < T; t++) {
    x_ok[t] = 16u * t + r < m;
    xrow[t] = x + (rows_u64)(x_ok[t] ? 16u * t + r : 0u) * ldx;
  }
  const rows_u32 steps = k / 16u;
  for (rows_u32 s = wave; s < steps; s += ROWS_WAVES)
    rows_step<T, VEC, false>(acc, xrow, x_ok, wrow, w_ok, 16u * s + lane_k, k);
  if (16u * steps < k && steps % ROWS_WAVES == wave)
    rows_step<T, VEC, true>(acc, xrow, x_ok, wrow, w_ok, 16u * steps + lane_k, k);
}

// Store this wave's partial sums for one output tile, acc[t], in scratch.
ROWS_INLINE void rows_store_partial(float* scratch, rows_f32x8 acc) {
  const rows_u32 wave = __builtin_amdgcn_workitem_id_x() >> 5, lane = rows_lane();
#pragma unroll
  for (rows_u32 e = 0; e < 8u; e++) scratch[(wave * 8u + e) * 32u + lane] = acc[(int)e];
}

// Element idx in [0, 256) of a tile: lane idx % 32 held it in acc[t][(idx / 32) % 8].
ROWS_INLINE rows_u32 rows_element_m(rows_u32 idx) {
  return ((idx >> 5) & 7u) + 8u * ((idx >> 4) & 1u);
}
ROWS_INLINE rows_u32 rows_element_n(rows_u32 idx) { return idx & 15u; }

// The tile's FP32 sum for element idx: the waves' partial sums added in wave order.
ROWS_INLINE float rows_group_sum(const float* scratch, rows_u32 idx) {
  float sum = scratch[idx];
#pragma unroll
  for (rows_u32 wave = 1; wave < ROWS_WAVES; wave++) sum += scratch[wave * 256u + idx];
  return sum;
}
"""

ROWS_MATMUL_BLOCK_SOURCE = f"#define ROWS_WAVES {ROWS_MATMUL_WAVES}u\n" + _BLOCK_BODY

_ENTRY_SOURCE = r"""
struct ChestnutRowsMatmulArgs {
  rows_u64 x, w, y;
  rows_u32 m, n, k, reserved;
};

extern "C" __attribute__((global, amdgpu_flat_work_group_size(ROWS_THREADS, ROWS_THREADS)))
void rows_matmul(ChestnutRowsMatmulArgs args) {
  __attribute__((shared, aligned(16))) float scratch[ROWS_SCRATCH_FLOATS];
  const rows_u32 n0 = __builtin_amdgcn_workgroup_id_x() * ROWS_TILE_N;
  const rows_u32 n_rows = args.n - n0 < ROWS_TILE_N ? args.n - n0 : ROWS_TILE_N;
  const rows_u32 m = args.m, n = args.n, k = args.k;
  const ROWS_GLOBAL rows_u16* x = (const ROWS_GLOBAL rows_u16*)args.x;
  const ROWS_GLOBAL rows_u16* w = (const ROWS_GLOBAL rows_u16*)args.w + (rows_u64)n0 * k;
  const bool vec = rows_vector_ok(x, k, w, k, k);
  rows_f32x8 acc[2] = {};
  if (m > 16u) {
    if (vec) rows_wave_partial<2, true>(acc, x, k, m, w, k, n_rows, k);
    else rows_wave_partial<2, false>(acc, x, k, m, w, k, n_rows, k);
  } else {
    if (vec) rows_wave_partial<1, true>(acc, x, k, m, w, k, n_rows, k);
    else rows_wave_partial<1, false>(acc, x, k, m, w, k, n_rows, k);
  }
  for (rows_u32 t = 0; 16u * t < m; t++) {
    if (t > 0u) chestnut_sync_wg();  // the previous tile's sums have been read
    rows_store_partial(scratch, t == 0u ? acc[0] : acc[1]);
    chestnut_sync_wg();
    for (rows_u32 idx = __builtin_amdgcn_workitem_id_x(); idx < 256u; idx += ROWS_THREADS) {
      const rows_u32 row = 16u * t + rows_element_m(idx), col = rows_element_n(idx);
      if (row >= m || col >= n_rows) continue;
      const float sum = rows_group_sum(scratch, idx);
      const rows_u64 at = (rows_u64)row * n + n0 + col;
#if OUT_F32
      ((ROWS_GLOBAL float*)args.y)[at] = sum;
#else
      // One rounding of the FP32 sum, to nearest even, like the WMMA matmul's outputs.
      ((ROWS_GLOBAL rows_u16*)args.y)[at] = __builtin_bit_cast(rows_u16, (CHESTNUT_ROUND)sum);
#endif
    }
  }
}
"""


def rows_matmul_kernel_source(
    dtype: AmdElementwiseDType, out_dtype: AmdElementwiseDType | None = None
) -> str:
    """Return the plain kernel: ``ROWS_MATMUL_BLOCK_SOURCE`` plus an entry that stores sums."""
    rounding_type = _rounding_type(dtype, out_dtype)
    return (
        f"#define ROWS_BF16 {int(dtype is AmdElementwiseDType.BF16)}\n"
        f"#define CHESTNUT_ROUND {rounding_type}\n"
        f"#define OUT_F32 {int(out_dtype is AmdElementwiseDType.FP32)}\n"
        + ROWS_MATMUL_BLOCK_SOURCE
        + _ENTRY_SOURCE
    )


@functools.lru_cache(maxsize=8)
def _compile_rows_matmul_kernel(
    dtype: AmdElementwiseDType,
    out_dtype: AmdElementwiseDType,
    arch: str,
    _comgr_version: tuple[int, int],
) -> "AmdKernelImage":
    return load_hsaco(compile_hip(rows_matmul_kernel_source(dtype, out_dtype), arch=arch))


def rows_matmul_kernel(
    dtype: AmdElementwiseDType,
    *,
    out_dtype: AmdElementwiseDType | None = None,
    arch: str = "gfx1200",
) -> "AmdKernelImage":
    out = dtype if out_dtype is None else out_dtype
    return _compile_rows_matmul_kernel(dtype, out, arch, comgr_version())
