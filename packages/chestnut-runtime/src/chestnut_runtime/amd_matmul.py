import functools
import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple, assert_never

from chestnut_runtime.amd_compiler import comgr_version, compile_hip, load_hsaco
from chestnut_runtime.amd_queue import _U32_MAX
from chestnut_runtime.amd_vector import AmdElementwiseDType, _validate_buffer_range

if TYPE_CHECKING:
    from chestnut_runtime.amd_compiler import AmdKernelImage

WMMA_MATMUL_TILE_M = 128
WMMA_MATMUL_TILE_N = 128
WMMA_MATMUL_LOCAL_THREADS = 128

_TILE_K = 32
_LDS_STRIDE = _TILE_K + 8
WMMA_MATMUL_LDS_BYTES = (WMMA_MATMUL_TILE_M + WMMA_MATMUL_TILE_N) * _LDS_STRIDE * 2

_KERNARG_FORMAT = "<3Q9q8I"
WMMA_MATMUL_KERNARG_SIZE = struct.calcsize(_KERNARG_FORMAT)
WMMA_MATMUL_MAX_SPAN_ELEMENTS = 1 << 31

_MAX_SPAN_BYTES = WMMA_MATMUL_MAX_SPAN_ELEMENTS * 2

_FLAG_A_MN = 1
_FLAG_A_VEC = 2
_FLAG_B_MN = 4
_FLAG_B_VEC = 8
_FLAG_C_VEC = 16
_VECTOR_ELEMENTS = 8
_VECTOR_BYTES = 16
_ELEMENT_SIZE = 2
_STRIDE_COUNT = 3


class WmmaDTypeDefines(NamedTuple):
    operand_type: str
    rounding_type: str
    wmma_builtin: str


def wmma_dtype_defines(dtype: AmdElementwiseDType) -> WmmaDTypeDefines | None:
    """Return WMMA codegen defines for supported input dtypes."""
    match dtype:
        case AmdElementwiseDType.FP16:
            return WmmaDTypeDefines(
                operand_type="_Float16",
                rounding_type="_Float16",
                wmma_builtin="__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12",
            )
        case AmdElementwiseDType.BF16:
            return WmmaDTypeDefines(
                operand_type="short",
                rounding_type="__bf16",
                wmma_builtin="__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12",
            )
        case (
            AmdElementwiseDType.FP32
            | AmdElementwiseDType.INT64
            | AmdElementwiseDType.INT32
            | AmdElementwiseDType.UINT8
            | AmdElementwiseDType.BOOL
        ):
            return None
        case unreachable:
            assert_never(unreachable)


@dataclass(frozen=True, slots=True)
class AmdMatmulOperand:
    va: int
    strides: tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class AmdWmmaMatmulSpec:
    dtype: AmdElementwiseDType
    batch: int
    m: int
    n: int
    k: int
    a: AmdMatmulOperand
    b: AmdMatmulOperand
    c: AmdMatmulOperand
    out_dtype: AmdElementwiseDType | None = None


def wmma_output_dtype(spec: AmdWmmaMatmulSpec) -> AmdElementwiseDType:
    return spec.dtype if spec.out_dtype is None else spec.out_dtype


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _tiles(spec: AmdWmmaMatmulSpec) -> tuple[int, int]:
    return (
        -(-spec.m // WMMA_MATMUL_TILE_M),
        -(-spec.n // WMMA_MATMUL_TILE_N),
    )


def _check_operand(name: str, operand: object) -> AmdMatmulOperand:
    if not isinstance(operand, AmdMatmulOperand):
        msg = f"WMMA matmul {name} must be an AmdMatmulOperand, got {operand!r}"
        raise TypeError(msg)
    strides = operand.strides
    if (
        not isinstance(strides, tuple)
        or len(strides) != _STRIDE_COUNT
        or not all(_is_int(stride) and 0 <= stride <= _U32_MAX for stride in strides)
    ):
        msg = f"WMMA matmul {name} needs three nonnegative u32 strides, got {strides!r}"
        raise ValueError(msg)
    return operand


def _operand_span(
    name: str, operand: AmdMatmulOperand, sizes: tuple[int, int, int], element_size: int
) -> tuple[int, int]:
    elements = 1 + sum(
        (size - 1) * stride for size, stride in zip(sizes, operand.strides, strict=True)
    )
    if elements * element_size > _MAX_SPAN_BYTES:
        msg = (
            f"WMMA matmul {name} spans {elements} elements; the kernel's 32-bit byte offsets "
            f"allow at most {_MAX_SPAN_BYTES // element_size}"
        )
        raise ValueError(msg)
    _validate_buffer_range(f"WMMA matmul {name}", operand.va, elements, element_size)
    return operand.va, elements * element_size


def _check_output_layout(spec: AmdWmmaMatmulSpec) -> None:
    if 0 in spec.c.strides:
        msg = f"WMMA matmul output must not have a zero stride, got {spec.c.strides!r}"
        raise ValueError(msg)
    # Sufficient non-overlap test: ordered by stride, each dimension steps past the whole
    # span of the smaller ones. Dense and padded row-major or transposed outputs pass.
    dims = sorted(
        (stride, size)
        for size, stride in zip((spec.batch, spec.m, spec.n), spec.c.strides, strict=True)
        if size > 1
    )
    span = 1
    for stride, size in dims:
        if stride < span:
            msg = f"WMMA matmul output overlaps itself with strides {spec.c.strides!r}"
            raise ValueError(msg)
        span = stride * (size - 1) + span


def validate_wmma_matmul_spec(spec: AmdWmmaMatmulSpec) -> tuple[tuple[int, int], ...]:
    if not isinstance(spec.dtype, AmdElementwiseDType) or wmma_dtype_defines(spec.dtype) is None:
        msg = f"WMMA matmul dtype must be BF16 or FP16, got {spec.dtype!r}"
        raise ValueError(msg)
    out_dtype = wmma_output_dtype(spec)
    if out_dtype not in {spec.dtype, AmdElementwiseDType.FP32}:
        msg = f"WMMA matmul output dtype must be {spec.dtype} or FP32, got {spec.out_dtype!r}"
        raise ValueError(msg)
    sizes = (spec.batch, spec.m, spec.n, spec.k)
    if not all(_is_int(size) and 0 < size <= _U32_MAX for size in sizes):
        msg = f"WMMA matmul batch, m, n and k must be positive u32 values, got {sizes!r}"
        raise ValueError(msg)
    a = _check_operand("a", spec.a)
    b = _check_operand("b", spec.b)
    c = _check_operand("c", spec.c)
    tiles_m, tiles_n = _tiles(spec)
    workgroups = spec.batch * tiles_m * tiles_n
    if workgroups * WMMA_MATMUL_LOCAL_THREADS > _U32_MAX:
        msg = f"WMMA matmul needs {workgroups} workgroups; one dispatch counts at most u32 threads"
        raise ValueError(msg)
    _check_output_layout(spec)
    spans = (
        _operand_span("a", a, (spec.batch, spec.m, spec.k), _ELEMENT_SIZE),
        _operand_span("b", b, (spec.batch, spec.k, spec.n), _ELEMENT_SIZE),
        _operand_span("c", c, (spec.batch, spec.m, spec.n), out_dtype.element_size),
    )
    c_va, c_bytes = spans[2]
    for name, (va, nbytes) in zip(("a", "b"), spans[:2], strict=True):
        if va < c_va + c_bytes and c_va < va + nbytes:
            msg = f"WMMA matmul output overlaps input {name}"
            raise ValueError(msg)
    return spans


def _vector_aligned(va: int, outer: tuple[tuple[int, int], ...]) -> bool:
    return va % _VECTOR_BYTES == 0 and all(
        size == 1 or stride % _VECTOR_ELEMENTS == 0 for size, stride in outer
    )


def _load_flags(  # noqa: PLR0913, PLR0917
    va: int,
    batch: tuple[int, int],
    rows: int,
    row_stride: int,
    k: int,
    k_stride: int,
) -> tuple[bool, bool]:
    if k_stride == 1 and k > 1:
        return False, _vector_aligned(va, (batch, (rows, row_stride)))
    if row_stride == 1 and rows > 1:
        return True, _vector_aligned(va, (batch, (k, k_stride)))
    return False, False


def wmma_matmul_flags(spec: AmdWmmaMatmulSpec) -> int:
    a_sb, a_sm, a_sk = spec.a.strides
    b_sb, b_sk, b_sn = spec.b.strides
    c_sb, c_sm, c_sn = spec.c.strides
    a_mn, a_vec = _load_flags(spec.a.va, (spec.batch, a_sb), spec.m, a_sm, spec.k, a_sk)
    b_mn, b_vec = _load_flags(spec.b.va, (spec.batch, b_sb), spec.n, b_sn, spec.k, b_sk)
    c_vec = (
        wmma_output_dtype(spec) is spec.dtype
        and c_sn == 1
        and _vector_aligned(spec.c.va, ((spec.batch, c_sb), (spec.m, c_sm)))
    )
    return (
        _FLAG_A_MN * a_mn
        + _FLAG_A_VEC * a_vec
        + _FLAG_B_MN * b_mn
        + _FLAG_B_VEC * b_vec
        + _FLAG_C_VEC * c_vec
    )


def wmma_matmul_kernargs(kernel: "AmdKernelImage", spec: AmdWmmaMatmulSpec) -> bytes:
    if kernel.kernarg_segment_size < WMMA_MATMUL_KERNARG_SIZE:
        msg = (
            f"WMMA matmul kernel kernarg segment {kernel.kernarg_segment_size} is smaller "
            f"than {WMMA_MATMUL_KERNARG_SIZE}"
        )
        raise ValueError(msg)
    tiles_m, tiles_n = _tiles(spec)
    return struct.pack(
        _KERNARG_FORMAT,
        spec.a.va,
        spec.b.va,
        spec.c.va,
        *spec.a.strides,
        *spec.b.strides,
        *spec.c.strides,
        spec.m,
        spec.n,
        spec.k,
        spec.batch,
        tiles_m,
        tiles_n,
        wmma_matmul_flags(spec),
        0,
    ).ljust(kernel.kernarg_segment_size, b"\0")


def wmma_matmul_launch(spec: AmdWmmaMatmulSpec) -> tuple[int, int]:
    tiles_m, tiles_n = _tiles(spec)
    workgroups = spec.batch * tiles_m * tiles_n
    return workgroups * WMMA_MATMUL_LOCAL_THREADS, WMMA_MATMUL_LOCAL_THREADS


_WMMA_SOURCE = r"""
#include "chestnut_common.hip.h"

typedef unsigned int u32;
typedef unsigned short u16;
typedef u32 u32x4 __attribute__((ext_vector_type(4)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef CHESTNUT_OPERAND operand8 __attribute__((ext_vector_type(8)));
typedef CHESTNUT_ROUND round_t;

#define BM 128
#define BN 128
#define RUNS (LBK / 8)
#define LDS_STRIDE (LBK + 8)
#define CS_STRIDE 72
#define THREADS 128
#define TM 4
#define TN 4
#define WN 2
#define FLAG_A_MN 1u
#define FLAG_A_VEC 2u
#define FLAG_B_MN 4u
#define FLAG_B_VEC 8u
#define FLAG_C_VEC 16u
#define GLOBAL __attribute__((address_space(1)))
#define INLINE static __attribute__((device, always_inline)) inline
typedef u32 kvec __attribute__((ext_vector_type(RUNS / 2)));
static_assert(LBK == 32 || LBK == 64, "MN-major blocks need four or eight K runs");
static_assert(4 * 32 * CS_STRIDE <= (BM + BN) * LDS_STRIDE, "result staging must fit in LDS");

struct ChestnutWmmaArgs {
  unsigned long long a, b, c;
  long long a_sb, a_sm, a_sk;  // a: batch, row (m), column (k)
  long long b_sb, b_sk, b_sn;  // b: batch, row (k), column (n)
  long long c_sb, c_sm, c_sn;
  u32 m, n, k, batch;
  u32 tiles_m, tiles_n;
  u32 flags, reserved;
};

INLINE u32 pack2(u32 lo, u32 hi) { return (lo & 0xFFFFu) | (hi << 16); }

INLINE u32 half_of(u32x4 x, u32 i) {
  const u32 word = x[i >> 1];
  return (i & 1u) ? word >> 16 : word & 0xFFFFu;
}

typedef unsigned char u8;
typedef const GLOBAL u8* gptr;

// LDS element offset of (row, k). The 16-byte K chunk is XOR-swizzled by bits 4-5 of the row:
// the eight rows an MN-major store instruction writes then spread over more banks, while
// the 16 rows one WMMA fragment read covers share one swizzle and keep their banks.
INLINE u32 lds_offset(u32 row, u32 k) {
  return row * LDS_STRIDE + ((((k >> 3) ^ (row >> 4)) & (LBK / 8 - 1)) << 3) + (k & 7);
}

// Every access is a uniform base plus a 32-bit byte offset: the host limits each operand to
// 2**31 elements, so offsets of in-bounds elements never wrap.
INLINE u32 load16(gptr base, u32 offset) { return *(const GLOBAL u16*)(base + offset); }
INLINE u32x4 load128(gptr base, u32 offset) { return *(const GLOBAL u32x4*)(base + offset); }

// Elements first..first+7 of a run starting at byte `offset` with byte step `step`, zero at
// or past `limit`. The loop stays rolled: it serves only edges and odd strides, and
// unrolling it would hoist every element offset out of the K loop into registers.
INLINE u32x4 load_run(gptr base, u32 offset, u32 step, u32 first, u32 limit) {
  unsigned long long lo = 0, hi = 0;
#pragma unroll 1
  for (u32 i = 0; i < 8u && first + i < limit; i++) {
    const unsigned long long e = load16(base, offset + i * step);
    if (i < 4u) lo |= e << (16u * i);
    else hi |= e << (16u * (i - 4u));
  }
  return (u32x4){(u32)lo, (u32)(lo >> 32), (u32)hi, (u32)(hi >> 32)};
}

// The thread's MN-major block: rows r0..r0+7 and K values k0..k0+RUNS-1. Eight lanes span
// 64 consecutive rows, so each load instruction reads 128 contiguous bytes per K value.
INLINE u32 block_row(u32 tid) { return ((tid & 7u) + 8u * ((tid >> 5) & 1u)) * 8u; }
INLINE u32 block_k(u32 tid) { return (((tid & 31u) >> 3) + 4u * (tid >> 6)) * RUNS; }

// Load one operand's K stage into registers. K-major: register i holds row v/RUNS and K
// values 8*(v%RUNS).. for v = tid + i*THREADS. MN-major: register i holds K value
// block_k+i for rows block_row..block_row+7.
INLINE void load_tile(u32x4 regs[RUNS], bool mn, gptr base, u32 s_row, u32 s_k, u32 rows,
                      u32 ks, bool vec, u32 tid) {
  const u32 r0 = block_row(tid), k0 = block_k(tid);
#pragma unroll
  for (u32 i = 0; i < RUNS; i++) {
    const u32 v = tid + i * THREADS, row = v / RUNS, kk = v % RUNS * 8u;
    const u32 offset = mn ? (k0 + i) * s_k + r0 * s_row : row * s_row + kk * s_k;
    const u32 step = mn ? s_row : s_k;
    const u32 first = mn ? r0 : kk, limit = mn ? rows : ks;
    const bool inside = mn ? k0 + i < ks : row < rows;
    u32x4 value = (u32x4)(0u);
    if (inside) {
      if (vec && first + 8u <= limit) value = load128(base, offset);
      else value = load_run(base, offset, step, first, limit);
    }
    regs[i] = value;
  }
}

INLINE void store_tile(u16* dst, const u32x4 regs[RUNS], bool mn, u32 tid) {
  if (mn) {
    const u32 r0 = block_row(tid), k0 = block_k(tid);
#pragma unroll
    for (u32 row = 0; row < 8u; row++) {
      kvec w;
#pragma unroll
      for (u32 d = 0; d < RUNS / 2u; d++)
        w[d] = pack2(half_of(regs[2u * d], row), half_of(regs[2u * d + 1u], row));
      *(kvec*)(dst + lds_offset(r0 + row, k0)) = w;
    }
  } else {
#pragma unroll
    for (u32 i = 0; i < RUNS; i++) {
      const u32 v = tid + i * THREADS, row = v / RUNS, kk = v % RUNS * 8u;
      *(u32x4*)(dst + lds_offset(row, kk)) = regs[i];
    }
  }
}

// 20 KiB LDS/workgroup caps CU residency at 3 workgroups (6 Wave32 waves/SIMD); pinning
// amdgpu_waves_per_eu(6, 6) prevents OUT_F32=1 from hoisting both kk stages to 255 VGPRs.
extern "C" __attribute__((
    global, amdgpu_flat_work_group_size(THREADS, THREADS), amdgpu_waves_per_eu(6, 6)))
void wmma_matmul(ChestnutWmmaArgs args) {
  __attribute__((shared, aligned(16))) u16 smem[(BM + BN) * LDS_STRIDE];
  u16* As = smem;
  u16* Bs = smem + BM * LDS_STRIDE;
  const u32 tid = __builtin_amdgcn_workitem_id_x(), lane = tid & 31u, wave = tid >> 5;
  const u32 r = lane & 15u, g = lane >> 4;
  const u32 wrow = (wave / WN) * 16u * TM, wcol = (wave % WN) * 16u * TN;
  const u32 group = __builtin_amdgcn_workgroup_id_x(), tiles = args.tiles_m * args.tiles_n;
  const u32 bi = group / tiles, tile = group % tiles;
  const u32 brow = tile / args.tiles_n * BM, bcol = tile % args.tiles_n * BN;
  const u32 m_rem = args.m - brow, n_rem = args.n - bcol;
  const bool a_mn = args.flags & FLAG_A_MN, a_vec = args.flags & FLAG_A_VEC;
  const bool b_mn = args.flags & FLAG_B_MN, b_vec = args.flags & FLAG_B_VEC;
  const bool c_vec = args.flags & FLAG_C_VEC;
  // Byte strides; products wrap mod 2**32 but in-bounds offsets stay exact.
  const u32 a_sm = (u32)args.a_sm * 2u, a_sk = (u32)args.a_sk * 2u;
  const u32 b_sn = (u32)args.b_sn * 2u, b_sk = (u32)args.b_sk * 2u;
  const u32 c_sm = (u32)args.c_sm * OUT_BYTES, c_sn = (u32)args.c_sn * OUT_BYTES;
  const long long a_origin = (long long)bi * args.a_sb + (long long)brow * args.a_sm;
  const long long b_origin = (long long)bi * args.b_sb + (long long)bcol * args.b_sn;
  const long long c_origin = (long long)bi * args.c_sb + (long long)brow * args.c_sm +
                             (long long)bcol * args.c_sn;
  const u32 stages = args.k / LBK + (args.k % LBK != 0u);
  float8 acc[TM][TN] = {};
  u32x4 ra[RUNS], rb[RUNS];
  // Iteration s loads stage s into registers, computes stage s-1 from LDS while those loads
  // are in flight, then stores stage s. One site each keeps the image small.
  for (u32 s = 0; s <= stages; s++) {
    if (s < stages) {
      const u32 k0 = s * LBK;
      gptr a = (gptr)args.a + 2 * (a_origin + (long long)k0 * args.a_sk);
      gptr b = (gptr)args.b + 2 * (b_origin + (long long)k0 * args.b_sk);
      load_tile(ra, a_mn, a, a_sm, a_sk, m_rem, args.k - k0, a_vec, tid);
      load_tile(rb, b_mn, b, b_sn, b_sk, n_rem, args.k - k0, b_vec, tid);
    }
    if (s > 0u) {
#pragma unroll
      for (u32 kk = 0; kk < LBK; kk += 16u) {
        operand8 af[TM], bf[TN];
#pragma unroll
        for (u32 i = 0; i < TM; i++)
          af[i] = __builtin_bit_cast(
              operand8, *(const u32x4*)(As + lds_offset(wrow + i * 16u + r, kk + 8u * g)));
#pragma unroll
        for (u32 j = 0; j < TN; j++)
          bf[j] = __builtin_bit_cast(
              operand8, *(const u32x4*)(Bs + lds_offset(wcol + j * 16u + r, kk + 8u * g)));
#pragma unroll
        for (u32 i = 0; i < TM; i++)
#pragma unroll
          for (u32 j = 0; j < TN; j++) acc[i][j] = CHESTNUT_WMMA(af[i], bf[j], acc[i][j]);
      }
      chestnut_sync_wg();
    }
    if (s < stages) {
      store_tile(As, ra, a_mn, tid);
      store_tile(Bs, rb, b_mn, tid);
      chestnut_sync_wg();
    }
  }
  GLOBAL u8* __restrict__ c = (GLOBAL u8*)args.c + OUT_BYTES * c_origin;
#if OUT_F32
  // FP32 results are stored unrounded straight from the accumulators. Lane (r, g) holds
  // column r and rows e + 8g of each 16x16 tile, so one store writes two 64-byte row runs.
  (void)c_vec;
#pragma unroll
  for (u32 i = 0; i < TM; i++)
#pragma unroll
    for (u32 j = 0; j < TN; j++) {
      const u32 col = wcol + j * 16u + r;
#pragma unroll
      for (u32 e = 0; e < 8u; e++) {
        const u32 row = wrow + i * 16u + e + 8u * g;
        if (row < m_rem && col < n_rem)
          *(GLOBAL float*)(c + row * c_sm + col * c_sn) = acc[i][j][(int)e];
      }
    }
#else
  // The operand tiles are dead after the last barrier: each wave stages 32 rows of its
  // 64x64 result in LDS at a time, then writes rows of eight elements.
  u16* cs = smem + wave * 32u * CS_STRIDE;
#pragma unroll
  for (u32 half = 0; half < 2u; half++) {
#pragma unroll
    for (u32 ii = 0; ii < 2u; ii++)
#pragma unroll
      for (u32 j = 0; j < TN; j++)
#pragma unroll
        for (u32 e = 0; e < 8u; e++)
          cs[(ii * 16u + e + 8u * g) * CS_STRIDE + j * 16u + r] =
              __builtin_bit_cast(u16, (round_t)acc[2u * half + ii][j][(int)e]);
    chestnut_sync_wg();
#pragma unroll 1
    for (u32 it = 0; it < 8u; it++) {
      const u32 lrow = it * 4u + (lane >> 3), lcol = (lane & 7u) * 8u;
      const u32 row = wrow + half * 32u + lrow, col = wcol + lcol;
      const u32x4 v = *(const u32x4*)(cs + lrow * CS_STRIDE + lcol);
      if (row < m_rem) {
        u32 offset = row * c_sm + col * c_sn;
        if (c_vec && col + 8u <= n_rem) {
          *(GLOBAL u32x4*)(c + offset) = v;
        } else {
#pragma unroll
          for (u32 q = 0; q < 8u; q++) {
            if (col + q < n_rem) *(GLOBAL u16*)(c + offset) = (u16)half_of(v, q);
            offset += c_sn;
          }
        }
      }
    }
    chestnut_sync_wg();
  }
#endif
}
"""


def wmma_matmul_kernel_source(
    dtype: AmdElementwiseDType, out_dtype: AmdElementwiseDType | None = None
) -> str:
    defines = wmma_dtype_defines(dtype)
    if defines is None:
        msg = f"WMMA matmul dtype must be BF16 or FP16, got {dtype!r}"
        raise ValueError(msg)
    out_f32 = out_dtype is AmdElementwiseDType.FP32
    if out_dtype not in {None, dtype, AmdElementwiseDType.FP32}:
        msg = f"WMMA matmul output dtype must be {dtype} or FP32, got {out_dtype!r}"
        raise ValueError(msg)
    return (
        f"#define CHESTNUT_OPERAND {defines.operand_type}\n"
        f"#define CHESTNUT_ROUND {defines.rounding_type}\n"
        f"#define CHESTNUT_WMMA {defines.wmma_builtin}\n"
        f"#define OUT_F32 {int(out_f32)}\n"
        f"#define OUT_BYTES {4 if out_f32 else 2}\n"
        f"#define LBK {_TILE_K}\n" + _WMMA_SOURCE
    )


@functools.lru_cache(maxsize=8)
def _compile_wmma_matmul_kernel(
    dtype: AmdElementwiseDType,
    out_dtype: AmdElementwiseDType,
    arch: str,
    _comgr_version: tuple[int, int],
) -> "AmdKernelImage":
    return load_hsaco(compile_hip(wmma_matmul_kernel_source(dtype, out_dtype), arch=arch))


def wmma_matmul_kernel(
    dtype: AmdElementwiseDType,
    *,
    out_dtype: AmdElementwiseDType | None = None,
    arch: str = "gfx1200",
) -> "AmdKernelImage":
    out = dtype if out_dtype is None else out_dtype
    return _compile_wmma_matmul_kernel(dtype, out, arch, comgr_version())


FP32_MATMUL_TILE_M = 64
FP32_MATMUL_TILE_N = 64
FP32_MATMUL_LOCAL_THREADS = 256

_FP32_TILE_K = 16
_FP32_LDS_STRIDE = 66
FP32_MATMUL_LDS_BYTES = 2 * _FP32_TILE_K * _FP32_LDS_STRIDE * 4

_FP32_KERNARG_FORMAT = "<4Q10q8I"
FP32_MATMUL_KERNARG_SIZE = struct.calcsize(_FP32_KERNARG_FORMAT)

_FP32_ELEMENT_SIZE = 4
_I64_MAX = (1 << 63) - 1
_FP32_FLAG_A_M_CONTIG = 1
_FP32_FLAG_B_K_CONTIG = 2


@dataclass(frozen=True, slots=True)
class AmdFp32MatmulSpec:
    batch: int
    m: int
    n: int
    k: int
    a: AmdMatmulOperand
    b: AmdMatmulOperand
    c: AmdMatmulOperand
    bias_va: int = 0
    bias_stride: int = 1


def _fp32_tiles(spec: AmdFp32MatmulSpec) -> tuple[int, int]:
    return (
        -(-spec.m // FP32_MATMUL_TILE_M),
        -(-spec.n // FP32_MATMUL_TILE_N),
    )


def _check_fp32_operand(name: str, operand: object) -> AmdMatmulOperand:
    if not isinstance(operand, AmdMatmulOperand):
        msg = f"FP32 matmul {name} must be an AmdMatmulOperand, got {operand!r}"
        raise TypeError(msg)
    strides = operand.strides
    if (
        not isinstance(strides, tuple)
        or len(strides) != _STRIDE_COUNT
        or not all(_is_int(stride) and 0 <= stride <= _I64_MAX for stride in strides)
    ):
        msg = f"FP32 matmul {name} needs three nonnegative i64 strides, got {strides!r}"
        raise ValueError(msg)
    return operand


def _fp32_operand_span(
    name: str, operand: AmdMatmulOperand, sizes: tuple[int, int, int]
) -> tuple[int, int]:
    elements = 1 + sum(
        (size - 1) * stride for size, stride in zip(sizes, operand.strides, strict=True)
    )
    _validate_buffer_range(f"FP32 matmul {name}", operand.va, elements, _FP32_ELEMENT_SIZE)
    return operand.va, elements * _FP32_ELEMENT_SIZE


def _check_fp32_output_layout(spec: AmdFp32MatmulSpec) -> None:
    if 0 in spec.c.strides:
        msg = f"FP32 matmul output must not have a zero stride, got {spec.c.strides!r}"
        raise ValueError(msg)
    dims = sorted(
        (stride, size)
        for size, stride in zip((spec.batch, spec.m, spec.n), spec.c.strides, strict=True)
        if size > 1
    )
    span = 1
    for stride, size in dims:
        if stride < span:
            msg = f"FP32 matmul output overlaps itself with strides {spec.c.strides!r}"
            raise ValueError(msg)
        span = stride * (size - 1) + span


def validate_fp32_matmul_spec(spec: AmdFp32MatmulSpec) -> tuple[tuple[int, int], ...]:
    sizes = (spec.batch, spec.m, spec.n, spec.k)
    if not all(_is_int(size) and 0 < size <= _U32_MAX for size in sizes):
        msg = f"FP32 matmul batch, m, n and k must be positive u32 values, got {sizes!r}"
        raise ValueError(msg)
    a = _check_fp32_operand("a", spec.a)
    b = _check_fp32_operand("b", spec.b)
    c = _check_fp32_operand("c", spec.c)
    if not _is_int(spec.bias_va) or spec.bias_va < 0:
        msg = f"FP32 matmul bias_va must be 0 or a valid GPU VA, got {spec.bias_va!r}"
        raise ValueError(msg)
    if not _is_int(spec.bias_stride) or not 0 <= spec.bias_stride <= _I64_MAX:
        msg = f"FP32 matmul bias_stride must be a nonnegative i64, got {spec.bias_stride!r}"
        raise ValueError(msg)
    tiles_m, tiles_n = _fp32_tiles(spec)
    workgroups = spec.batch * tiles_m * tiles_n
    if workgroups * FP32_MATMUL_LOCAL_THREADS > _U32_MAX:
        msg = f"FP32 matmul needs {workgroups} workgroups; one dispatch counts at most u32 threads"
        raise ValueError(msg)
    _check_fp32_output_layout(spec)
    c_span = _fp32_operand_span("c", c, (spec.batch, spec.m, spec.n))
    a_span = _fp32_operand_span("a", a, (spec.batch, spec.m, spec.k))
    b_span = _fp32_operand_span("b", b, (spec.batch, spec.k, spec.n))
    inputs: list[tuple[str, tuple[int, int]]] = [("a", a_span), ("b", b_span)]
    if spec.bias_va != 0:
        bias_elements = 1 + (spec.n - 1) * spec.bias_stride
        _validate_buffer_range("FP32 matmul bias", spec.bias_va, bias_elements, _FP32_ELEMENT_SIZE)
        inputs.append(("bias", (spec.bias_va, bias_elements * _FP32_ELEMENT_SIZE)))
    c_va, c_bytes = c_span
    for name, (va, nbytes) in inputs:
        if va < c_va + c_bytes and c_va < va + nbytes:
            msg = f"FP32 matmul output overlaps input {name}"
            raise ValueError(msg)
    return (c_span, *(span for _, span in inputs))


def fp32_matmul_flags(spec: AmdFp32MatmulSpec) -> int:
    _, a_sm, a_sk = spec.a.strides
    _, b_sk, b_sn = spec.b.strides
    a_m_contig = a_sk != 1 and a_sm == 1 and spec.m > 1
    b_k_contig = b_sn != 1 and b_sk == 1 and spec.k > 1
    return _FP32_FLAG_A_M_CONTIG * a_m_contig + _FP32_FLAG_B_K_CONTIG * b_k_contig


def fp32_matmul_kernargs(kernel: "AmdKernelImage", spec: AmdFp32MatmulSpec) -> bytes:
    if kernel.kernarg_segment_size < FP32_MATMUL_KERNARG_SIZE:
        msg = (
            f"FP32 matmul kernel kernarg segment {kernel.kernarg_segment_size} is smaller "
            f"than {FP32_MATMUL_KERNARG_SIZE}"
        )
        raise ValueError(msg)
    tiles_m, tiles_n = _fp32_tiles(spec)
    return struct.pack(
        _FP32_KERNARG_FORMAT,
        spec.a.va,
        spec.b.va,
        spec.c.va,
        spec.bias_va,
        *spec.a.strides,
        *spec.b.strides,
        *spec.c.strides,
        spec.bias_stride,
        spec.m,
        spec.n,
        spec.k,
        spec.batch,
        tiles_m,
        tiles_n,
        fp32_matmul_flags(spec),
        0,
    ).ljust(kernel.kernarg_segment_size, b"\0")


def fp32_matmul_launch(spec: AmdFp32MatmulSpec) -> tuple[int, int]:
    tiles_m, tiles_n = _fp32_tiles(spec)
    workgroups = spec.batch * tiles_m * tiles_n
    return workgroups * FP32_MATMUL_LOCAL_THREADS, FP32_MATMUL_LOCAL_THREADS


_FP32_MATMUL_SOURCE = r"""
#include "chestnut_common.hip.h"

typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long i64;

#define FP32_BM 64u
#define FP32_BN 64u
#define FP32_BK 16u
#define FP32_LDS_STRIDE 66u
#define FP32_THREADS 256u
#define FP32_TM 4u
#define FP32_TN 4u
#define FP32_FLAG_A_M_CONTIG 1u
#define FP32_FLAG_B_K_CONTIG 2u
#define GLOBAL __attribute__((address_space(1)))
#define INLINE static __attribute__((device, always_inline)) inline

struct ChestnutFp32MatmulArgs {
  u64 a, b, c, bias;
  i64 a_sb, a_sm, a_sk;
  i64 b_sb, b_sk, b_sn;
  i64 c_sb, c_sm, c_sn;
  i64 bias_stride;
  u32 m, n, k, batch;
  u32 tiles_m, tiles_n;
  u32 flags, reserved;
};

INLINE void load_fp32_a(float regs[4], bool m_contig, const GLOBAL float* base,
                        i64 s_m, i64 s_k, u32 m_rem, u32 k_rem, u32 tid) {
#pragma unroll
  for (u32 q = 0u; q < 4u; ++q) {
    const u32 idx = tid + q * FP32_THREADS;
    const u32 ar = m_contig ? (tid & 63u) : (idx >> 4);
    const u32 ak = m_contig ? ((tid >> 6) + q * 4u) : (idx & 15u);
    regs[q] = (ar < m_rem && ak < k_rem) ? base[(i64)ar * s_m + (i64)ak * s_k] : 0.0f;
  }
}

INLINE void store_fp32_a(float* dst, const float regs[4], bool m_contig, u32 tid) {
#pragma unroll
  for (u32 q = 0u; q < 4u; ++q) {
    const u32 idx = tid + q * FP32_THREADS;
    const u32 ar = m_contig ? (tid & 63u) : (idx >> 4);
    const u32 ak = m_contig ? ((tid >> 6) + q * 4u) : (idx & 15u);
    dst[ak * FP32_LDS_STRIDE + ar] = regs[q];
  }
}

INLINE void load_fp32_b(float regs[4], bool k_contig, const GLOBAL float* base,
                        i64 s_k, i64 s_n, u32 k_rem, u32 n_rem, u32 tid) {
#pragma unroll
  for (u32 q = 0u; q < 4u; ++q) {
    const u32 idx = tid + q * FP32_THREADS;
    const u32 bk = k_contig ? (idx & 15u) : (idx >> 6);
    const u32 bn = k_contig ? (idx >> 4) : (idx & 63u);
    regs[q] = (bk < k_rem && bn < n_rem) ? base[(i64)bk * s_k + (i64)bn * s_n] : 0.0f;
  }
}

INLINE void store_fp32_b(float* dst, const float regs[4], bool k_contig, u32 tid) {
#pragma unroll
  for (u32 q = 0u; q < 4u; ++q) {
    const u32 idx = tid + q * FP32_THREADS;
    const u32 bk = k_contig ? (idx & 15u) : (idx >> 6);
    const u32 bn = k_contig ? (idx >> 4) : (idx & 63u);
    dst[bk * FP32_LDS_STRIDE + bn] = regs[q];
  }
}

extern "C" __attribute__((global, amdgpu_flat_work_group_size(FP32_THREADS, FP32_THREADS)))
void fp32_matmul(ChestnutFp32MatmulArgs args) {
  __attribute__((shared, aligned(16))) float smem[2u * FP32_BK * FP32_LDS_STRIDE];
  float* As = smem;
  float* Bs = smem + FP32_BK * FP32_LDS_STRIDE;
  const u32 tid = __builtin_amdgcn_workitem_id_x();
  const u32 tx = tid & 15u;
  const u32 ty = tid >> 4;
  const u32 group = __builtin_amdgcn_workgroup_id_x();
  const u32 tiles = args.tiles_m * args.tiles_n;
  const u32 bi = group / tiles;
  const u32 tile = group % tiles;
  const u32 brow = (tile / args.tiles_n) * FP32_BM;
  const u32 bcol = (tile % args.tiles_n) * FP32_BN;
  const u32 m_rem = args.m - brow;
  const u32 n_rem = args.n - bcol;
  const bool a_m_contig = (args.flags & FP32_FLAG_A_M_CONTIG) != 0u;
  const bool b_k_contig = (args.flags & FP32_FLAG_B_K_CONTIG) != 0u;

  const i64 a_origin = (i64)bi * args.a_sb + (i64)brow * args.a_sm;
  const i64 b_origin = (i64)bi * args.b_sb + (i64)bcol * args.b_sn;
  const i64 c_origin = (i64)bi * args.c_sb + (i64)brow * args.c_sm + (i64)bcol * args.c_sn;
  const u32 stages = args.k / FP32_BK + (u32)(args.k % FP32_BK != 0u);

  float acc[FP32_TM][FP32_TN] = {};
  float ra[4], rb[4];

  for (u32 s = 0u; s <= stages; ++s) {
    if (s < stages) {
      const u32 k0 = s * FP32_BK;
      const GLOBAL float* a_ptr = (const GLOBAL float*)args.a + a_origin + (i64)k0 * args.a_sk;
      const GLOBAL float* b_ptr = (const GLOBAL float*)args.b + b_origin + (i64)k0 * args.b_sk;
      load_fp32_a(ra, a_m_contig, a_ptr, args.a_sm, args.a_sk, m_rem, args.k - k0, tid);
      load_fp32_b(rb, b_k_contig, b_ptr, args.b_sk, args.b_sn, args.k - k0, n_rem, tid);
    }
    if (s > 0u) {
#pragma unroll
      for (u32 kk = 0u; kk < FP32_BK; ++kk) {
        const u32 a_base = kk * FP32_LDS_STRIDE + ty * FP32_TM;
        const u32 b_base = kk * FP32_LDS_STRIDE + tx;
        float af[FP32_TM];
        float bf[FP32_TN];
#pragma unroll
        for (u32 i = 0u; i < FP32_TM; ++i) af[i] = As[a_base + i];
#pragma unroll
        for (u32 j = 0u; j < FP32_TN; ++j) bf[j] = Bs[b_base + j * 16u];
#pragma unroll
        for (u32 i = 0u; i < FP32_TM; ++i) {
#pragma unroll
          for (u32 j = 0u; j < FP32_TN; ++j) {
            acc[i][j] = __builtin_fmaf(af[i], bf[j], acc[i][j]);
          }
        }
      }
      chestnut_sync_wg();
    }
    if (s < stages) {
      store_fp32_a(As, ra, a_m_contig, tid);
      store_fp32_b(Bs, rb, b_k_contig, tid);
      chestnut_sync_wg();
    }
  }

  GLOBAL float* __restrict__ c_ptr = (GLOBAL float*)args.c + c_origin;
  float bias_vals[FP32_TN] = {};
  if (args.bias != 0ULL) {
    const GLOBAL float* bias_ptr = (const GLOBAL float*)args.bias;
#pragma unroll
    for (u32 j = 0u; j < FP32_TN; ++j) {
      const u32 col = tx + j * 16u;
      if (col < n_rem) {
        bias_vals[j] = bias_ptr[(i64)(bcol + col) * args.bias_stride];
      }
    }
  }
#pragma unroll
  for (u32 i = 0u; i < FP32_TM; ++i) {
    const u32 row = ty * FP32_TM + i;
    if (row < m_rem) {
      const i64 row_off = (i64)row * args.c_sm;
#pragma unroll
      for (u32 j = 0u; j < FP32_TN; ++j) {
        const u32 col = tx + j * 16u;
        if (col < n_rem) {
          c_ptr[row_off + (i64)col * args.c_sn] =
              (args.bias != 0ULL) ? (acc[i][j] + bias_vals[j]) : acc[i][j];
        }
      }
    }
  }
}
"""


def fp32_matmul_kernel_source() -> str:
    return _FP32_MATMUL_SOURCE


@functools.lru_cache(maxsize=4)
def _compile_fp32_matmul_kernel(arch: str, _comgr_version: tuple[int, int]) -> "AmdKernelImage":
    return load_hsaco(compile_hip(_FP32_MATMUL_SOURCE, arch=arch))


def fp32_matmul_kernel(*, arch: str = "gfx1200") -> "AmdKernelImage":
    return _compile_fp32_matmul_kernel(arch, comgr_version())
