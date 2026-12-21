"""Fused decode-step kernels for Qwen3-ASR's decoder, for 1 to 32 streams at once.

A decode step reads every weight once. With several streams (several clips decoded side by
side, each its own token, position and cache), one read of a weight row serves every
stream: the runtime's few-row block (``ROWS_MATMUL_BLOCK_SOURCE``) multiplies each 16 rows
of a weight matrix by the operand rows of all streams on the matrix instruction, in FP32.
The block reads its operand rows as BF16 from device memory, so the residual stream ``x``
stays FP32 and each multiply's operand is rounded to BF16 once, where it is made:

- ``norm_rows`` (``attn_norm``, ``mlp_norm``, ``final_norm``): ``h = gain * RMSNorm(x)``
  per stream, in FP32, rounded to BF16. One work group per stream.
- ``project_rows`` (``attn_in``, ``head``): ``out = h W^T`` for up to three matrices, FP32.
- ``gated_rows`` (``mlp_in``): ``act = silu(h gate^T) * (h up^T)``, rounded to BF16.
- ``residual_rows`` (``attn_out``, ``mlp_out``): ``x += v W^T`` in place, FP32.

Three more kernels read no weight matrix: ``embed`` (each stream's token's row of the
embedding), ``attend`` (q/k norm, RoPE, the cache write and attention over the cache, one
work group per stream and query head, its output ``o`` rounded to BF16) and ``finish``
(argmax per stream, then advance that stream's state). Each stream's token, position,
output count and done flag live in a device buffer, ``state`` ``[streams, STATE_SIZE]``, so
one captured graph serves every token.

Done streams. ``finish`` sets a stream's done flag once it stores an end token. From then on
that stream writes nothing: ``embed``, ``norm_rows``, ``attend`` and ``finish`` return at
their stream's flag, and the weight kernels, which compute every stream's rows together,
store only the rows of live streams. A weight kernel can skip its weights only when every
stream is done: ``all_done``, one int32 word, is nonzero then, and each weight kernel
returns at its first statement when it is set. ``embed``, the first launch of a step,
derives the word from every stream's flag (as the step before left them) and writes it only
when it changes. So the first step replayed after every stream has ended writes the word
(and nothing else) and reads no weight; the steps after it read no weight and write nothing.

One compiled kernel per shape of work, with every size an argument, so all layers share the
images and one stream runs the same code as 32. Every input is a device buffer, so the
launches can be captured in a graph. Each public function checks its tensors and returns an
``AmdCustomLaunchSpec``; launch it with ``context.run_amd_custom_kernel(spec)``.
"""

import math
import struct
from dataclasses import dataclass
from enum import IntEnum, StrEnum

import torch

from chestnut_runtime import (
    AMD_CUSTOM_MAX_LDS_BYTES,
    GEMV_BLOCK_SOURCE,
    GEMV_LOCAL_THREADS,
    ROWS_MATMUL_BLOCK_SOURCE,
    ROWS_MATMUL_LOCAL_THREADS,
    ROWS_MATMUL_MAX_K,
    ROWS_MATMUL_MAX_M,
    ROWS_MATMUL_TILE_N,
    AmdCustomLaunchSpec,
    AmdKernelImage,
    lint_hip_kernel,
)

_U32_MAX = 0xFFFFFFFF
_MAX_MATRICES = 3
_FP32_BYTES = 4
_BF16_BYTES = 2
_DONE_BYTES = 4

MAX_STREAMS = ROWS_MATMUL_MAX_M  # the few-row block multiplies at most 32 operand rows


class DecodeKernel(StrEnum):
    """The compiled kernels; each value is its entry point's name."""

    NORM_ROWS = "norm_rows"
    PROJECT_ROWS = "project_rows"
    GATED_ROWS = "gated_rows"
    RESIDUAL_ROWS = "residual_rows"
    EMBED = "embed"
    ATTEND = "attend"
    FINISH = "finish"


class Norm(StrEnum):
    """The three RMSNorms of a step, by the launch label each gets."""

    ATTN = "attn_norm"  # input_layernorm, before attn_in
    MLP = "mlp_norm"  # post_attention_layernorm, before mlp_in
    FINAL = "final_norm"  # the final norm, before head


class StateField(IntEnum):
    """Index of each value in a stream's row of ``state``, int32 [streams, STATE_SIZE]."""

    TOKEN = 0  # the token this step consumes; finish stores the next one here
    POSITION = 1  # the cache slot this step's key and value go to
    COUNT = 2  # how many tokens finish has written to this stream's row of out
    DONE = 3  # nonzero once finish has written an end token: the stream then writes nothing


STATE_SIZE = len(StateField)
# attend keeps one FP32 score per slot and one partial output per wave in LDS.
ATTEND_MAX_SLOTS = 2048
ATTEND_MAX_HEAD_DIM = 128
_ATTEND_MIN_HEAD_DIM = 8  # one 16-byte load of BF16 per lane
FINISH_MAX_END_TOKENS = 8  # the end-token buffer finish reads holds this many int32 ids
_ALIGN = 16
_STATE_BYTES = STATE_SIZE * 4


# The state layout, the done checks, attend's LDS limits and finish's end-token buffer.
_STATE_SOURCE = (
    "".join(f"#define STATE_{field.name} {field.value}\n" for field in StateField)
    + f"#define STATE_SIZE {STATE_SIZE}ull\n"
    + r"""
#define DECODE_GLOBAL __attribute__((address_space(1)))
#define DECODE_INLINE static __attribute__((device, always_inline, unused)) inline
// Stream s's row of the int32 state buffer, and whether its done flag is set.
#define STREAM_STATE(state, s) ((DECODE_GLOBAL int*)(state) + (unsigned long long)(s) * STATE_SIZE)
#define STREAM_DONE(state, s) (STREAM_STATE(state, s)[STATE_DONE] != 0)
// The done word: nonzero once every stream is done.
#define ALL_DONE(word) (*(const DECODE_GLOBAL int*)(word) != 0)
"""
    + f"#define ATTEND_MAX_SLOTS {ATTEND_MAX_SLOTS}u\n"
    + f"#define ATTEND_MAX_DIM {ATTEND_MAX_HEAD_DIM}u\n"
    + f"#define FINISH_MAX_END_TOKENS {FINISH_MAX_END_TOKENS}u\n"
)

# What the three weight kernels share around the rows block.
_ROWS_SOURCE = r"""
DECODE_INLINE rows_u32 decode_tiles(rows_u32 n) {
  return n / ROWS_TILE_N + (n % ROWS_TILE_N != 0u);
}

// acc[t] += this wave's share of x[16 t .. 16 t + 15] . w[0 .. n_rows)^T: x is stream 0's
// operand row (stream s's is s * k values on), m the stream count (1 to 32), w the group's
// first weight row (rows k apart), n_rows in 1..16. Streams at or past m and weight rows at
// or past n_rows are never read.
DECODE_INLINE void decode_product(rows_f32x8 acc[2], const ROWS_GLOBAL rows_u16* x, rows_u32 m,
                                  const ROWS_GLOBAL rows_u16* w, rows_u32 n_rows, rows_u32 k) {
  const bool vec = rows_vector_ok(x, k, w, k, k);
  if (m > 16u) {
    if (vec) rows_wave_partial<2, true>(acc, x, k, m, w, k, n_rows, k);
    else rows_wave_partial<2, false>(acc, x, k, m, w, k, n_rows, k);
  } else {
    if (vec) rows_wave_partial<1, true>(acc, x, k, m, w, k, n_rows, k);
    else rows_wave_partial<1, false>(acc, x, k, m, w, k, n_rows, k);
  }
}

// With every thread: the group's FP32 sums, one 16-stream tile at a time, each passed to
// store(stream, row, sum) for stream < m and row < n_rows (row counts from the group's first
// weight row). The sums are added in a fixed order: deterministic.
template <typename Store>
DECODE_INLINE void decode_store(float* scratch, const rows_f32x8 acc[2], rows_u32 m,
                                rows_u32 n_rows, Store store) {
  for (rows_u32 t = 0; 16u * t < m; t++) {
    if (t > 0u) chestnut_sync_wg();  // the last tile's sums have been read
    rows_store_partial(scratch, t == 0u ? acc[0] : acc[1]);
    chestnut_sync_wg();
    for (rows_u32 idx = __builtin_amdgcn_workitem_id_x(); idx < 256u; idx += ROWS_THREADS) {
      const rows_u32 stream = 16u * t + rows_element_m(idx), row = rows_element_n(idx);
      if (stream < m && row < n_rows) store(stream, row, rows_group_sum(scratch, idx));
    }
  }
}
"""

_ENTRY_SOURCES = {
    DecodeKernel.NORM_ROWS: r"""
struct NormRowsArgs {
  unsigned long long x, gain, h, state;
  gemv_u32 k;
  float eps;
};

// attn_norm, mlp_norm and final_norm. One work group per stream s:
// h[s][i] = gain[i] * (x[s][i] * rsqrt(mean(x[s]^2) + eps)) in FP32, as the reference RMSNorm
// computes it, then rounded to BF16 (nearest even): the operand of the weight kernel after
// it. Each thread squares the elements it reads; each wave sums its 32 lanes; after a
// barrier every thread adds the 32 wave sums in the same order, so all hold the same scale.
extern "C" __attribute__((global, amdgpu_flat_work_group_size(GEMV_THREADS, GEMV_THREADS)))
void norm_rows(NormRowsArgs args) {
  __attribute__((shared)) float wave_sums[GEMV_ROWS];
  const gemv_u32 stream = __builtin_amdgcn_workgroup_id_x();
  if (STREAM_DONE(args.state, stream)) return;
  const gemv_u32 tid = __builtin_amdgcn_workitem_id_x(), k = args.k;
  const GEMV_GLOBAL float* x = (const GEMV_GLOBAL float*)args.x + (unsigned long long)stream * k;
  float squares = 0.0f;
  for (gemv_u32 i = tid; i < k; i += GEMV_THREADS) squares = __builtin_fmaf(x[i], x[i], squares);
  squares = gemv_wave_sum(squares);
  if (gemv_lane() == 0u) wave_sums[tid >> 5] = squares;
  chestnut_sync_wg();
  float total = 0.0f;
  for (gemv_u32 w = 0; w < GEMV_ROWS; w++) total += wave_sums[w];
  const float scale = 1.0f / __builtin_sqrtf(total / (float)k + args.eps);
  const GEMV_GLOBAL gemv_u16* gain = (const GEMV_GLOBAL gemv_u16*)args.gain;
  GEMV_GLOBAL gemv_u16* h = (GEMV_GLOBAL gemv_u16*)args.h + (unsigned long long)stream * k;
  for (gemv_u32 i = tid; i < k; i += GEMV_THREADS)
    h[i] = __builtin_bit_cast(gemv_u16, (__bf16)(gemv_low(gain[i]) * (x[i] * scale)));
}
""",
    DecodeKernel.PROJECT_ROWS: r"""
struct ProjectRowsArgs {
  unsigned long long h, w0, w1, w2, out, state, all_done;
  rows_u32 k, n0, n1, n2, streams;
};

// attn_in (q, k and v projections) and head (the tied embedding): for every live stream s,
// out[s] = [w0 h[s], w1 h[s], w2 h[s]] in FP32 (row stride n0 + n1 + n2). One work group per
// 16 rows of one matrix: groups run through w0's tiles, then w1's, then w2's, so none
// straddles two matrices. Each group reads its weight rows once for all streams.
extern "C" __attribute__((global, amdgpu_flat_work_group_size(ROWS_THREADS, ROWS_THREADS)))
void project_rows(ProjectRowsArgs args) {
  __attribute__((shared, aligned(16))) float scratch[ROWS_SCRATCH_FLOATS];
  if (ALL_DONE(args.all_done)) return;
  rows_u32 tile = __builtin_amdgcn_workgroup_id_x(), column = 0u, n = args.n0;
  unsigned long long w = args.w0;
  const rows_u32 tiles0 = decode_tiles(args.n0), tiles1 = decode_tiles(args.n1);
  if (tile >= tiles0) {
    tile -= tiles0;
    column = args.n0;
    n = args.n1;
    w = args.w1;
    if (tile >= tiles1) {
      tile -= tiles1;
      column += args.n1;
      n = args.n2;
      w = args.w2;
    }
  }
  const rows_u32 first = tile * ROWS_TILE_N;
  if (first >= n) return;  // past w2's last tile: no launch has such a group
  const rows_u32 n_rows = n - first < ROWS_TILE_N ? n - first : ROWS_TILE_N;
  const rows_u32 k = args.k, width = args.n0 + args.n1 + args.n2;
  rows_f32x8 acc[2] = {};
  decode_product(acc, (const ROWS_GLOBAL rows_u16*)args.h, args.streams,
                 (const ROWS_GLOBAL rows_u16*)w + (unsigned long long)first * k, n_rows, k);
  DECODE_GLOBAL float* out = (DECODE_GLOBAL float*)args.out + column + first;
  decode_store(scratch, acc, args.streams, n_rows, [&](rows_u32 stream, rows_u32 row, float sum) {
    if (!STREAM_DONE(args.state, stream)) out[(unsigned long long)stream * width + row] = sum;
  });
}
""",
    DecodeKernel.GATED_ROWS: r"""
struct GatedRowsArgs {
  unsigned long long h, gate, up, act, state, all_done;
  rows_u32 n, k, streams;
};

// mlp_in. One work group per 16 rows of both matrices: for every live stream s and row r,
// act[s][r] = silu(gate[r] . h[s]) * (up[r] . h[s]), computed in FP32 and rounded to BF16
// (nearest even), the operand of mlp_out.
extern "C" __attribute__((global, amdgpu_flat_work_group_size(ROWS_THREADS, ROWS_THREADS)))
void gated_rows(GatedRowsArgs args) {
  __attribute__((shared, aligned(16))) float scratch[ROWS_SCRATCH_FLOATS];
  if (ALL_DONE(args.all_done)) return;
  const rows_u32 first = __builtin_amdgcn_workgroup_id_x() * ROWS_TILE_N;
  const rows_u32 n_rows = args.n - first < ROWS_TILE_N ? args.n - first : ROWS_TILE_N;
  const rows_u32 k = args.k, m = args.streams;
  const unsigned long long offset = (unsigned long long)first * k;
  const ROWS_GLOBAL rows_u16* h = (const ROWS_GLOBAL rows_u16*)args.h;
  rows_f32x8 gate[2] = {}, up[2] = {};
  decode_product(gate, h, m, (const ROWS_GLOBAL rows_u16*)args.gate + offset, n_rows, k);
  decode_product(up, h, m, (const ROWS_GLOBAL rows_u16*)args.up + offset, n_rows, k);
  DECODE_GLOBAL rows_u16* act = (DECODE_GLOBAL rows_u16*)args.act + first;
  const rows_u32 idx = __builtin_amdgcn_workitem_id_x();  // threads 0..255 own one sum each
  for (rows_u32 t = 0; 16u * t < m; t++) {
    if (t > 0u) chestnut_sync_wg();  // the last tile's sums have been read
    rows_store_partial(scratch, t == 0u ? gate[0] : gate[1]);
    chestnut_sync_wg();
    const float g = idx < 256u ? rows_group_sum(scratch, idx) : 0.0f;
    chestnut_sync_wg();
    rows_store_partial(scratch, t == 0u ? up[0] : up[1]);
    chestnut_sync_wg();
    if (idx >= 256u) continue;
    const rows_u32 stream = 16u * t + rows_element_m(idx), row = rows_element_n(idx);
    if (stream >= m || row >= n_rows || STREAM_DONE(args.state, stream)) continue;
    const float value = g / (1.0f + __builtin_expf(-g)) * rows_group_sum(scratch, idx);
    act[(unsigned long long)stream * args.n + row] = __builtin_bit_cast(rows_u16, (__bf16)value);
  }
}
""",
    DecodeKernel.RESIDUAL_ROWS: r"""
struct ResidualRowsArgs {
  unsigned long long v, w, x, state, all_done;
  rows_u32 n, k, streams;
};

// attn_out and mlp_out. One work group per 16 rows of w: for every live stream s and row r,
// the residual stream in place, x[s][r] += w[r] . v[s] (v BF16, x FP32).
extern "C" __attribute__((global, amdgpu_flat_work_group_size(ROWS_THREADS, ROWS_THREADS)))
void residual_rows(ResidualRowsArgs args) {
  __attribute__((shared, aligned(16))) float scratch[ROWS_SCRATCH_FLOATS];
  if (ALL_DONE(args.all_done)) return;
  const rows_u32 first = __builtin_amdgcn_workgroup_id_x() * ROWS_TILE_N;
  const rows_u32 n_rows = args.n - first < ROWS_TILE_N ? args.n - first : ROWS_TILE_N;
  const rows_u32 k = args.k;
  rows_f32x8 acc[2] = {};
  decode_product(acc, (const ROWS_GLOBAL rows_u16*)args.v, args.streams,
                 (const ROWS_GLOBAL rows_u16*)args.w + (unsigned long long)first * k, n_rows, k);
  DECODE_GLOBAL float* x = (DECODE_GLOBAL float*)args.x + first;
  decode_store(scratch, acc, args.streams, n_rows, [&](rows_u32 stream, rows_u32 row, float sum) {
    if (!STREAM_DONE(args.state, stream)) x[(unsigned long long)stream * args.n + row] += sum;
  });
}
""",
    DecodeKernel.EMBED: r"""
struct EmbedArgs {
  unsigned long long state, all_done, table, x;
  gemv_u32 vocab, hidden, streams;
};

// The done word, from wave 0 of group 0: lane s reads stream s's flag, and the word becomes
// 1 when no stream is live, 0 otherwise. It is written only when that changes it.
DECODE_INLINE void maintain_all_done(unsigned long long state, unsigned long long word,
                                     gemv_u32 streams) {
  const gemv_u32 lane = __builtin_amdgcn_workitem_id_x();
  if (lane >= 32u) return;
  const bool live = lane < streams && !STREAM_DONE(state, lane);
  const int every_done = __builtin_amdgcn_ballot_w32(live) == 0u ? 1 : 0;
  DECODE_GLOBAL int* all_done = (DECODE_GLOBAL int*)word;
  if (lane == 0u && *all_done != every_done) *all_done = every_done;
}

// The first launch of a step. Group 0 keeps the done word; then one work group per stream s:
// x[s] = table[token of s] as FP32, each thread copying every 1024th value. A token outside
// [0, vocab) writes nothing, so x[s] keeps its old value.
extern "C" __attribute__((global, amdgpu_flat_work_group_size(GEMV_THREADS, GEMV_THREADS)))
void embed(EmbedArgs args) {
  const gemv_u32 stream = __builtin_amdgcn_workgroup_id_x();
  if (stream == 0u) maintain_all_done(args.state, args.all_done, args.streams);
  if (STREAM_DONE(args.state, stream)) return;
  const gemv_u32 token = (gemv_u32)STREAM_STATE(args.state, stream)[STATE_TOKEN];
  if (token >= args.vocab) return;
  const GEMV_GLOBAL gemv_u16* row = (const GEMV_GLOBAL gemv_u16*)args.table +
                                    (unsigned long long)token * args.hidden;
  GEMV_GLOBAL float* x = (GEMV_GLOBAL float*)args.x + (unsigned long long)stream * args.hidden;
  for (gemv_u32 i = __builtin_amdgcn_workitem_id_x(); i < args.hidden; i += GEMV_THREADS)
    x[i] = gemv_low(row[i]);
}
""",
    DecodeKernel.ATTEND: r"""
struct AttendArgs {
  unsigned long long qkv, q_gain, k_gain, cos, sin, state, k_cache, v_cache, o;
  gemv_u32 heads, kv_heads, dim, slots;
  float eps, scale;
};

#define ATTEND_UNROLL 4u  // cache rows each lane has in flight

// Sum over the lanes whose indices differ only in bits `high` down to `low` (powers of
// two, low >= 1), by butterfly exchange; those lanes all end with the same bits. Call it
// with all 32 lanes of the wave.
GEMV_INLINE float attend_lane_sum(float v, gemv_u32 high, gemv_u32 low) {
  const int lane = (int)gemv_lane();
  for (gemv_u32 offset = high; offset >= low; offset >>= 1) {
    const int bits = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((lane ^ (int)offset) << 2, bits));
  }
  return v;
}

// Sum (or maximum) over the whole group, the same bits in every thread: a butterfly in each
// wave, then each wave reads the 32 wave results (one per lane) and runs the same butterfly
// over them, so every wave adds them in the same order. `scratch` is 32 floats of LDS that
// no other reduction uses.
GEMV_INLINE float attend_group_sum(float v, float* scratch) {
  v = gemv_wave_sum(v);
  if (gemv_lane() == 0u) scratch[__builtin_amdgcn_workitem_id_x() >> 5] = v;
  chestnut_sync_wg();
  return gemv_wave_sum(scratch[gemv_lane()]);
}

GEMV_INLINE float attend_wave_max(float v) {
  const int lane = (int)gemv_lane();
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const int bits = __builtin_bit_cast(int, v);
    const float other =
        __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((lane ^ offset) << 2, bits));
    v = __builtin_fmaxf(v, other);
  }
  return v;
}

GEMV_INLINE float attend_group_max(float v, float* scratch) {
  v = attend_wave_max(v);
  if (gemv_lane() == 0u) scratch[__builtin_amdgcn_workitem_id_x() >> 5] = v;
  chestnut_sync_wg();
  return attend_wave_max(scratch[gemv_lane()]);
}

// Element t of x * cos + rotate_half(x) * sin, rounded after each operation as the
// reference's separate tensor operations are (no fused multiply-add).
GEMV_INLINE float attend_rope(const float* x, gemv_u32 t, gemv_u32 half, float c, float s) {
#pragma clang fp contract(off)
  const float rotated = t < half ? -x[t + half] : x[t - half];
  return x[t] * c + rotated * s;
}

// This lane's eight values of cache row (slot, kv_head) of one stream's cache, which starts
// at `cache`: one 16-byte load of BF16.
GEMV_INLINE gemv_u32x4 attend_load(unsigned long long cache, const AttendArgs& args,
                                   gemv_u32 slot, gemv_u32 kv_head, gemv_u32 segment) {
  const unsigned long long row = (unsigned long long)slot * args.kv_heads + kv_head;
  return ((const GEMV_GLOBAL gemv_u32x4*)cache)[row * (args.dim >> 3) + segment];
}

GEMV_INLINE void attend_unpack(gemv_u32x4 w, float* out) {
  out[0] = gemv_low(w.x);
  out[1] = gemv_high(w.x);
  out[2] = gemv_low(w.y);
  out[3] = gemv_high(w.y);
  out[4] = gemv_low(w.z);
  out[5] = gemv_high(w.z);
  out[6] = gemv_low(w.w);
  out[7] = gemv_high(w.w);
}

// One work group per stream and query head (group g: stream g / heads, head g % heads):
// o[s][head] = softmax(scale * q . K_s[0..p]) V_s[0..p], p stream s's position, K_s and V_s
// its own caches; no stream reads another's. Query head h reads KV head h / (heads /
// kv_heads). Four steps, each ending in a barrier:
//   1. Threads t < dim load q[t], k[t] and v[t] of this head from the stream's row of qkv;
//      RMSNorm over the head (gain * x * rsqrt(mean(x^2) + eps)), then RoPE with row p of cos
//      and sin. k and v are rounded to BF16, as the cache holds them; the first query head of
//      each KV head writes them to slot p. Every head keeps its own copy in LDS and reads slot
//      p from there, so no work group waits for another's write.
//   2. Scores: dim/8 lanes share one cache row, eight values per lane, so a wave covers
//      32 / (dim/8) slots per load (two at dim 128) and the group 32 times that. Each lane
//      multiplies its eight keys by its eight q values; a butterfly over the row's lanes
//      sums them; scores[slot] = scale * sum, for slots 0..p.
//   3. Softmax in place: the maximum over the scores, then e = exp(score - max) and their
//      sum, both reduced over the group (a butterfly in each wave, then one over the 32
//      wave results).
//   4. Output: with the same lane layout, each lane accumulates e[slot] * V[slot] for its
//      eight dims over its slots; a butterfly adds the wave's slots, each wave writes its
//      partial row to LDS, and threads t < dim add the 32 partials in order, divide by the
//      sum of the exponentials and round to BF16 (nearest even), the operand of attn_out.
// A done stream, or a position outside [0, slots), writes nothing at all.
extern "C" __attribute__((global, amdgpu_flat_work_group_size(GEMV_THREADS, GEMV_THREADS)))
void attend(AttendArgs args) {
  __attribute__((shared)) float scores[ATTEND_MAX_SLOTS];
  __attribute__((shared)) float partial[GEMV_ROWS * ATTEND_MAX_DIM];
  __attribute__((shared)) float q_normed[ATTEND_MAX_DIM], k_normed[ATTEND_MAX_DIM];
  __attribute__((shared)) float q_rotated[ATTEND_MAX_DIM];
  __attribute__((shared)) float k_new[ATTEND_MAX_DIM], v_new[ATTEND_MAX_DIM];
  __attribute__((shared)) float q_sums[GEMV_ROWS], k_sums[GEMV_ROWS];
  __attribute__((shared)) float maxima[GEMV_ROWS], sums[GEMV_ROWS];

  const gemv_u32 stream = __builtin_amdgcn_workgroup_id_x() / args.heads;
  if (STREAM_DONE(args.state, stream)) return;
  const gemv_u32 position = (gemv_u32)STREAM_STATE(args.state, stream)[STATE_POSITION];
  if (position >= args.slots) return;
  const gemv_u32 tid = __builtin_amdgcn_workitem_id_x(), lane = gemv_lane();
  const gemv_u32 dim = args.dim, head = __builtin_amdgcn_workgroup_id_x() % args.heads;
  const gemv_u32 group = args.heads / args.kv_heads, kv_head = head / group;
  // This stream's row of qkv and o, and its caches.
  const unsigned long long width = (args.heads + 2ull * args.kv_heads) * dim;
  const unsigned long long cache_bytes = 2ull * args.slots * args.kv_heads * dim;
  const unsigned long long k_cache = args.k_cache + stream * cache_bytes;
  const unsigned long long v_cache = args.v_cache + stream * cache_bytes;

  // 1. Norm, RoPE, and the new cache entries.
  const GEMV_GLOBAL float* qkv = (const GEMV_GLOBAL float*)args.qkv + stream * width;
  const bool owner = tid < dim;  // this thread owns element tid of q, k and v
  const float q = owner ? qkv[head * dim + tid] : 0.0f;
  const float k = owner ? qkv[(args.heads + kv_head) * dim + tid] : 0.0f;
  const float v = owner ? qkv[(args.heads + args.kv_heads + kv_head) * dim + tid] : 0.0f;
  const float size = (float)dim;
  const float q_scale = 1.0f / __builtin_sqrtf(attend_group_sum(q * q, q_sums) / size + args.eps);
  const float k_scale = 1.0f / __builtin_sqrtf(attend_group_sum(k * k, k_sums) / size + args.eps);
  if (owner) {
    q_normed[tid] = gemv_low(((const GEMV_GLOBAL gemv_u16*)args.q_gain)[tid]) * (q * q_scale);
    k_normed[tid] = gemv_low(((const GEMV_GLOBAL gemv_u16*)args.k_gain)[tid]) * (k * k_scale);
  }
  chestnut_sync_wg();
  if (owner) {
    const unsigned long long at = (unsigned long long)position * dim + tid;
    const float c = ((const GEMV_GLOBAL float*)args.cos)[at];
    const float s = ((const GEMV_GLOBAL float*)args.sin)[at];
    q_rotated[tid] = attend_rope(q_normed, tid, dim >> 1, c, s);
    const __bf16 k_bf16 = (__bf16)attend_rope(k_normed, tid, dim >> 1, c, s);
    const __bf16 v_bf16 = (__bf16)v;  // round to nearest even, as the BF16 cache stores it
    k_new[tid] = (float)k_bf16;
    v_new[tid] = (float)v_bf16;
    if (head % group == 0u) {
      const unsigned long long row = (unsigned long long)position * args.kv_heads + kv_head;
      ((GEMV_GLOBAL gemv_u16*)k_cache)[row * dim + tid] = __builtin_bit_cast(gemv_u16, k_bf16);
      ((GEMV_GLOBAL gemv_u16*)v_cache)[row * dim + tid] = __builtin_bit_cast(gemv_u16, v_bf16);
    }
  }
  chestnut_sync_wg();

  // 2. Scores. `lanes` lanes read one row; this lane holds its eight values at `segment`.
  const gemv_u32 lanes = dim >> 3, segment = lane & (lanes - 1u);
  const gemv_u32 first = tid / lanes, step = GEMV_THREADS / lanes;  // slots per load round
  float qs[8];
  for (gemv_u32 j = 0; j < 8u; j++) qs[j] = q_rotated[segment * 8u + j];
  for (gemv_u32 base = 0; base <= position; base += ATTEND_UNROLL * step) {
    gemv_u32x4 rows[ATTEND_UNROLL];
#pragma unroll
    for (gemv_u32 u = 0; u < ATTEND_UNROLL; u++) {
      const gemv_u32 slot = base + u * step + first;
      rows[u] = (gemv_u32x4)(0u);
      if (slot < position) rows[u] = attend_load(k_cache, args, slot, kv_head, segment);
    }
#pragma unroll
    for (gemv_u32 u = 0; u < ATTEND_UNROLL; u++) {
      const gemv_u32 slot = base + u * step + first;
      float key[8];
      attend_unpack(rows[u], key);
      if (slot == position)
        for (gemv_u32 j = 0; j < 8u; j++) key[j] = k_new[segment * 8u + j];
      float dot = 0.0f;
      for (gemv_u32 j = 0; j < 8u; j++) dot = __builtin_fmaf(qs[j], key[j], dot);
      dot = attend_lane_sum(dot, lanes >> 1, 1u);
      if (segment == 0u && slot <= position) scores[slot] = dot * args.scale;
    }
  }
  chestnut_sync_wg();

  // 3. Softmax: exponentials in place, and their sum.
  float top = -__builtin_inff();
  for (gemv_u32 i = tid; i <= position; i += GEMV_THREADS) top = __builtin_fmaxf(top, scores[i]);
  top = attend_group_max(top, maxima);
  float total = 0.0f;
  for (gemv_u32 i = tid; i <= position; i += GEMV_THREADS) {
    const float e = __builtin_expf(scores[i] - top);
    scores[i] = e;
    total += e;
  }
  total = attend_group_sum(total, sums);  // its barrier also publishes the exponentials

  // 4. Weighted sum of the values.
  float acc[8] = {};
  for (gemv_u32 base = 0; base <= position; base += ATTEND_UNROLL * step) {
    gemv_u32x4 rows[ATTEND_UNROLL];
#pragma unroll
    for (gemv_u32 u = 0; u < ATTEND_UNROLL; u++) {
      const gemv_u32 slot = base + u * step + first;
      rows[u] = (gemv_u32x4)(0u);
      if (slot < position) rows[u] = attend_load(v_cache, args, slot, kv_head, segment);
    }
#pragma unroll
    for (gemv_u32 u = 0; u < ATTEND_UNROLL; u++) {
      const gemv_u32 slot = base + u * step + first;
      if (slot > position) continue;
      float value[8];
      attend_unpack(rows[u], value);
      if (slot == position)
        for (gemv_u32 j = 0; j < 8u; j++) value[j] = v_new[segment * 8u + j];
      const float e = scores[slot];
      for (gemv_u32 j = 0; j < 8u; j++) acc[j] = __builtin_fmaf(e, value[j], acc[j]);
    }
  }
  for (gemv_u32 j = 0; j < 8u; j++) acc[j] = attend_lane_sum(acc[j], 16u, lanes);
  if (lane < lanes)
    for (gemv_u32 j = 0; j < 8u; j++) partial[(tid >> 5) * dim + segment * 8u + j] = acc[j];
  chestnut_sync_wg();
  if (owner) {
    float sum = 0.0f;
    for (gemv_u32 w = 0; w < GEMV_ROWS; w++) sum += partial[w * dim + tid];
    GEMV_GLOBAL gemv_u16* o =
        (GEMV_GLOBAL gemv_u16*)args.o + (unsigned long long)stream * args.heads * dim;
    o[head * dim + tid] = __builtin_bit_cast(gemv_u16, (__bf16)(sum / total));
  }
}
""",
    DecodeKernel.FINISH: r"""
struct FinishArgs {
  unsigned long long logits, state, out, end_tokens;
  gemv_u32 vocab, max_new, end_count;
};

// Does (value, index) come before (best, best_index) in torch.argmax's order? NaN ranks
// above every number, then larger values; equal values go to the lower index.
GEMV_INLINE bool finish_ahead(float value, gemv_u32 index, float best, gemv_u32 best_index) {
  const bool value_nan = __builtin_isnan(value), best_nan = __builtin_isnan(best);
  if (value_nan != best_nan) return value_nan;
  if (!value_nan && value != best) return value > best;
  return index < best_index;
}

// The last launch of a step, one work group per stream s: token = argmax(logits[s]),
// out[s][count] = token, position += 1, count += 1, and done = 1 if the token is one of the
// first end_count ids in end_tokens. Each thread keeps the first maximum of the values it
// reads (16 bytes at a time from the first 16-byte boundary of the stream's row, one at a
// time before it and after the last whole 16 bytes), a butterfly picks each wave's, and
// thread 0 picks among the 32 waves and updates the stream's state. Every comparison is
// finish_ahead, a total order, so the result does not depend on which thread read what. A
// count outside [0, max_new) writes nothing, so the stream's state stops advancing.
extern "C" __attribute__((global, amdgpu_flat_work_group_size(GEMV_THREADS, GEMV_THREADS)))
void finish(FinishArgs args) {
  __attribute__((shared)) float wave_best[GEMV_ROWS];
  __attribute__((shared)) gemv_u32 wave_index[GEMV_ROWS];
  const gemv_u32 stream = __builtin_amdgcn_workgroup_id_x();
  if (STREAM_DONE(args.state, stream)) return;
  GEMV_GLOBAL int* state = STREAM_STATE(args.state, stream);
  const int count = state[STATE_COUNT];
  if ((gemv_u32)count >= args.max_new) return;
  const gemv_u32 tid = __builtin_amdgcn_workitem_id_x(), vocab = args.vocab;
  const GEMV_GLOBAL float* logits =
      (const GEMV_GLOBAL float*)args.logits + (unsigned long long)stream * vocab;
  float best = -__builtin_inff();
  gemv_u32 index = 0xFFFFFFFFu;  // behind every real index, so element 0 beats it
  // Values before the row's first 16-byte boundary (none for stream 0), one at a time.
  const gemv_u32 misaligned = (gemv_u32)(((unsigned long long)logits >> 2) & 3ull);
  const gemv_u32 lead = ((4u - misaligned) & 3u) < vocab ? (4u - misaligned) & 3u : vocab;
  for (gemv_u32 i = tid; i < lead; i += GEMV_THREADS) {
    if (finish_ahead(logits[i], i, best, index)) {
      best = logits[i];
      index = i;
    }
  }
  const gemv_u32 fours = (vocab - lead) >> 2;
  const GEMV_GLOBAL gemv_f32x4* body = (const GEMV_GLOBAL gemv_f32x4*)(logits + lead);
  for (gemv_u32 g = tid; g < fours; g += GEMV_THREADS) {
    const gemv_f32x4 v = body[g];
    const float values[4] = {v.x, v.y, v.z, v.w};
    for (gemv_u32 j = 0; j < 4u; j++) {
      if (finish_ahead(values[j], lead + 4u * g + j, best, index)) {
        best = values[j];
        index = lead + 4u * g + j;
      }
    }
  }
  for (gemv_u32 i = lead + 4u * fours + tid; i < vocab; i += GEMV_THREADS) {
    if (finish_ahead(logits[i], i, best, index)) {
      best = logits[i];
      index = i;
    }
  }
  const int lane = (int)gemv_lane();
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const int source = (lane ^ offset) << 2;
    const float other = __builtin_bit_cast(
        float, __builtin_amdgcn_ds_bpermute(source, __builtin_bit_cast(int, best)));
    const gemv_u32 other_index = (gemv_u32)__builtin_amdgcn_ds_bpermute(source, (int)index);
    if (finish_ahead(other, other_index, best, index)) {
      best = other;
      index = other_index;
    }
  }
  if (lane == 0) {
    wave_best[tid >> 5] = best;
    wave_index[tid >> 5] = index;
  }
  chestnut_sync_wg();
  if (tid != 0u) return;
  for (gemv_u32 w = 1; w < GEMV_ROWS; w++) {
    if (finish_ahead(wave_best[w], wave_index[w], best, index)) {
      best = wave_best[w];
      index = wave_index[w];
    }
  }
  GEMV_GLOBAL int* out = (GEMV_GLOBAL int*)args.out + (unsigned long long)stream * args.max_new;
  out[count] = (int)index;
  state[STATE_TOKEN] = (int)index;
  state[STATE_POSITION] += 1;
  state[STATE_COUNT] = count + 1;
  const GEMV_GLOBAL int* end_tokens = (const GEMV_GLOBAL int*)args.end_tokens;
  for (gemv_u32 i = 0; i < args.end_count && i < FINISH_MAX_END_TOKENS; i++)
    if (end_tokens[i] == (int)index) state[STATE_DONE] = 1;
}
""",
}


# Both blocks, BF16 operands: the GEMV block's helpers serve the per-stream kernels, the rows
# block the weight kernels. Each marks its helpers unused, so every kernel takes both.
_BLOCK_SOURCE = (
    "#define GEMV_W_BF16 1\n"
    + GEMV_BLOCK_SOURCE
    + "#define ROWS_BF16 1\n"
    + ROWS_MATMUL_BLOCK_SOURCE
    + _STATE_SOURCE
    + _ROWS_SOURCE
)


def kernel_source(kernel: DecodeKernel) -> str:
    """Return the HIP source of ``kernel``: the two blocks, the shared helpers, its entry."""
    return _BLOCK_SOURCE + _ENTRY_SOURCES[kernel]


@dataclass(frozen=True, slots=True)
class DecodeKernels:
    """The compiled images, one per ``DecodeKernel``; build once with ``compile_decode_kernels``."""

    norm_rows: AmdKernelImage
    project_rows: AmdKernelImage
    gated_rows: AmdKernelImage
    residual_rows: AmdKernelImage
    embed: AmdKernelImage
    attend: AmdKernelImage
    finish: AmdKernelImage

    def image(self, kernel: DecodeKernel) -> AmdKernelImage:
        match kernel:
            case DecodeKernel.NORM_ROWS:
                return self.norm_rows
            case DecodeKernel.PROJECT_ROWS:
                return self.project_rows
            case DecodeKernel.GATED_ROWS:
                return self.gated_rows
            case DecodeKernel.RESIDUAL_ROWS:
                return self.residual_rows
            case DecodeKernel.EMBED:
                return self.embed
            case DecodeKernel.ATTEND:
                return self.attend
            case DecodeKernel.FINISH:
                return self.finish


def compile_decode_kernels(arch: str = "gfx1200") -> DecodeKernels:
    """Compile and lint the kernels: strict warnings, no spills, launch limits checked."""
    images = {
        kernel: lint_hip_kernel(
            kernel_source(kernel),
            kernel_name=kernel.value,
            arch=arch,
            max_lds_bytes=AMD_CUSTOM_MAX_LDS_BYTES,
        ).image
        for kernel in DecodeKernel
    }
    return DecodeKernels(
        norm_rows=images[DecodeKernel.NORM_ROWS],
        project_rows=images[DecodeKernel.PROJECT_ROWS],
        gated_rows=images[DecodeKernel.GATED_ROWS],
        residual_rows=images[DecodeKernel.RESIDUAL_ROWS],
        embed=images[DecodeKernel.EMBED],
        attend=images[DecodeKernel.ATTEND],
        finish=images[DecodeKernel.FINISH],
    )


def _check_streams(streams: int) -> None:
    if not 1 <= streams <= MAX_STREAMS:
        msg = f"streams must be in [1, {MAX_STREAMS}] (the few-row block's rows), got {streams}"
        raise ValueError(msg)


def _check_k(k: int) -> None:
    if not 0 < k <= ROWS_MATMUL_MAX_K:
        msg = f"k must be in [1, {ROWS_MATMUL_MAX_K}], got {k}"
        raise ValueError(msg)


def _tiles(rows: int) -> int:
    """Work groups for ``rows`` weight rows, 16 to a group."""
    return -(-rows // ROWS_MATMUL_TILE_N)


def _check_groups(groups: int, label: str) -> None:
    if groups * ROWS_MATMUL_LOCAL_THREADS > _U32_MAX:
        msg = f"{label} needs {groups} work groups; one dispatch counts at most u32 threads"
        raise ValueError(msg)


def _check_rows(rows: int) -> None:
    if rows <= 0 or _tiles(rows) * ROWS_MATMUL_LOCAL_THREADS > _U32_MAX:
        msg = f"rows must be positive and fit one dispatch, got {rows}"
        raise ValueError(msg)


def _check_eps(eps: float) -> None:
    if not eps > 0.0:
        msg = f"eps must be positive, got {eps}"
        raise ValueError(msg)


def _check_disjoint(
    written: tuple[int, int], read: tuple[tuple[int, int], ...], kernel: DecodeKernel
) -> None:
    va, nbytes = written
    for other, other_bytes in read:
        if other < va + nbytes and va < other + other_bytes:
            msg = f"{kernel.value}: the output at 0x{va:X} overlaps an input at 0x{other:X}"
            raise ValueError(msg)


def _launch_spec(  # noqa: PLR0913, PLR0917 - one launch's parts
    image: AmdKernelImage,
    kernargs: bytes,
    groups: int,
    sizes: tuple[int, ...],
    reads: tuple[tuple[int, int], ...],
    writes: tuple[tuple[int, int], ...],
    label: str,
) -> AmdCustomLaunchSpec:
    if len(kernargs) > image.kernarg_segment_size:
        msg = (
            f"{label}: {len(kernargs)} bytes of arguments, "
            f"the kernel takes {image.kernarg_segment_size}"
        )
        raise ValueError(msg)
    # Both blocks run 1024 threads to a group (the unit tests check it).
    return AmdCustomLaunchSpec(
        kernel=image,
        kernargs=kernargs.ljust(image.kernarg_segment_size, b"\0"),
        global_threads=groups * GEMV_LOCAL_THREADS,
        local_threads=GEMV_LOCAL_THREADS,
        read_spans=reads,
        write_spans=writes,
        kernel_name=label,
        sizes=sizes,
    )


@dataclass(frozen=True, slots=True)
class Rows:
    """A row-major BF16 matrix on the device: its address and its row count."""

    address: int
    count: int


@dataclass(frozen=True, slots=True)
class NormRowsArgs:
    """``h[s] = gain * RMSNorm(x[s])`` rounded to BF16, for each stream whose flag is clear."""

    state: int  # int32 [streams, STATE_SIZE]: only the done flags are read
    x: int  # FP32 [streams, k]
    gain: int  # BF16 [k]
    h: int  # BF16 [streams, k]
    streams: int
    k: int
    eps: float
    label: Norm

    def __post_init__(self) -> None:
        _check_streams(self.streams)
        _check_k(self.k)
        _check_eps(self.eps)
        _check_disjoint(self._writes()[0], self._reads(), DecodeKernel.NORM_ROWS)

    def _reads(self) -> tuple[tuple[int, int], ...]:
        return (
            (self.x, self.streams * self.k * _FP32_BYTES),
            (self.gain, self.k * _BF16_BYTES),
            (self.state, self.streams * _STATE_BYTES),
        )

    def _writes(self) -> tuple[tuple[int, int], ...]:
        return ((self.h, self.streams * self.k * _BF16_BYTES),)

    def launch_spec(self, image: AmdKernelImage) -> AmdCustomLaunchSpec:
        kernargs = struct.pack("<4QIf", self.x, self.gain, self.h, self.state, self.k, self.eps)
        sizes, reads, writes = (self.streams, self.k), self._reads(), self._writes()
        label = str(self.label)  # the trace's label: the plain string, not the enum
        return _launch_spec(image, kernargs, self.streams, sizes, reads, writes, label)


@dataclass(frozen=True, slots=True)
class ProjectRowsArgs:
    """``out[s] = [W h[s] for W in matrices]`` in FP32 for each live stream; width ``k``.

    Nothing is read past the done word once it is set, and a done stream's row of the
    output is never written; the same holds for every weight record here.
    """

    state: int  # int32 [streams, STATE_SIZE]: only the done flags are read
    all_done: int  # int32 [1]
    h: int  # BF16 [streams, k]
    matrices: tuple[Rows, ...]  # one to three BF16 [count, k]
    out: int  # FP32 [streams, sum of counts]
    streams: int
    k: int
    label: str

    def __post_init__(self) -> None:
        _check_streams(self.streams)
        _check_k(self.k)
        if not 1 <= len(self.matrices) <= _MAX_MATRICES:
            msg = f"project_rows takes one to three matrices, got {len(self.matrices)}"
            raise ValueError(msg)
        for matrix in self.matrices:
            _check_rows(matrix.count)
        _check_groups(self.groups, self.label)
        _check_disjoint(self._writes()[0], self._reads(), DecodeKernel.PROJECT_ROWS)

    @property
    def rows(self) -> int:
        return sum(matrix.count for matrix in self.matrices)

    @property
    def groups(self) -> int:
        """One work group per 16 rows of each matrix: no group straddles two."""
        return sum(_tiles(matrix.count) for matrix in self.matrices)

    def _reads(self) -> tuple[tuple[int, int], ...]:
        weights = tuple((m.address, m.count * self.k * _BF16_BYTES) for m in self.matrices)
        return (
            (self.h, self.streams * self.k * _BF16_BYTES),
            *weights,
            (self.state, self.streams * _STATE_BYTES),
            (self.all_done, _DONE_BYTES),
        )

    def _writes(self) -> tuple[tuple[int, int], ...]:
        return ((self.out, self.streams * self.rows * _FP32_BYTES),)

    def launch_spec(self, image: AmdKernelImage) -> AmdCustomLaunchSpec:
        padded = (*self.matrices, *(Rows(0, 0),) * (_MAX_MATRICES - len(self.matrices)))
        kernargs = struct.pack(
            "<7Q5I",
            self.h,
            *(matrix.address for matrix in padded),
            self.out,
            self.state,
            self.all_done,
            self.k,
            *(matrix.count for matrix in padded),
            self.streams,
        )
        sizes, reads, writes = (self.streams, self.rows, self.k), self._reads(), self._writes()
        return _launch_spec(image, kernargs, self.groups, sizes, reads, writes, self.label)


@dataclass(frozen=True, slots=True)
class GatedRowsArgs:
    """``act[s][r] = silu(gate[r] . h[s]) * (up[r] . h[s])`` rounded to BF16, live streams."""

    state: int  # int32 [streams, STATE_SIZE]: only the done flags are read
    all_done: int  # int32 [1]
    h: int  # BF16 [streams, k]
    gate: int  # BF16 [n, k]
    up: int  # BF16 [n, k]
    act: int  # BF16 [streams, n]
    streams: int
    n: int
    k: int

    def __post_init__(self) -> None:
        _check_streams(self.streams)
        _check_k(self.k)
        _check_rows(self.n)
        _check_disjoint(self._writes()[0], self._reads(), DecodeKernel.GATED_ROWS)

    def _reads(self) -> tuple[tuple[int, int], ...]:
        matrix = self.n * self.k * _BF16_BYTES
        return (
            (self.h, self.streams * self.k * _BF16_BYTES),
            (self.gate, matrix),
            (self.up, matrix),
            (self.state, self.streams * _STATE_BYTES),
            (self.all_done, _DONE_BYTES),
        )

    def _writes(self) -> tuple[tuple[int, int], ...]:
        return ((self.act, self.streams * self.n * _BF16_BYTES),)

    def launch_spec(self, image: AmdKernelImage) -> AmdCustomLaunchSpec:
        addresses = (self.h, self.gate, self.up, self.act, self.state, self.all_done)
        kernargs = struct.pack("<6Q3I", *addresses, self.n, self.k, self.streams)
        groups, reads, writes = _tiles(self.n), self._reads(), self._writes()
        sizes = (self.streams, self.n, self.k)
        return _launch_spec(image, kernargs, groups, sizes, reads, writes, "mlp_in")


@dataclass(frozen=True, slots=True)
class ResidualRowsArgs:
    """``x[s][r] += w[r] . v[s]`` for ``r < n`` and every live stream, in place."""

    state: int  # int32 [streams, STATE_SIZE]: only the done flags are read
    all_done: int  # int32 [1]
    v: int  # BF16 [streams, k]
    w: int  # BF16 [n, k]
    x: int  # FP32 [streams, n], read and written
    streams: int
    n: int
    k: int
    label: str

    def __post_init__(self) -> None:
        _check_streams(self.streams)
        _check_k(self.k)
        _check_rows(self.n)
        # x is read where it is written, so it is exempt from its own read span.
        v, w, x, state, all_done = self._reads()
        _check_disjoint(x, (v, w, state, all_done), DecodeKernel.RESIDUAL_ROWS)

    def _reads(self) -> tuple[tuple[int, int], ...]:
        return (
            (self.v, self.streams * self.k * _BF16_BYTES),
            (self.w, self.n * self.k * _BF16_BYTES),
            (self.x, self.streams * self.n * _FP32_BYTES),
            (self.state, self.streams * _STATE_BYTES),
            (self.all_done, _DONE_BYTES),
        )

    def launch_spec(self, image: AmdKernelImage) -> AmdCustomLaunchSpec:
        addresses = (self.v, self.w, self.x, self.state, self.all_done)
        kernargs = struct.pack("<5Q3I", *addresses, self.n, self.k, self.streams)
        writes = ((self.x, self.streams * self.n * _FP32_BYTES),)
        sizes, groups = (self.streams, self.n, self.k), _tiles(self.n)
        return _launch_spec(image, kernargs, groups, sizes, self._reads(), writes, self.label)


def _check_positive(name: str, value: int) -> None:
    if not 0 < value <= _U32_MAX:
        msg = f"{name} must be a positive u32 value, got {value}"
        raise ValueError(msg)


def _check_aligned(name: str, address: int, alignment: int, why: str) -> None:
    if address % alignment != 0:
        msg = f"{name} at 0x{address:X} must be {alignment}-byte aligned: {why}"
        raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class EmbedArgs:
    """``x[s] = table[token of s]`` as FP32 for each live stream; keeps the done word.

    A token outside [0, vocab) writes nothing to its stream's row.
    """

    state: int  # int32 [streams, STATE_SIZE]
    all_done: int  # int32 [1], written when it changes
    table: int  # BF16 [vocab, hidden]
    x: int  # FP32 [streams, hidden]
    streams: int
    vocab: int
    hidden: int

    def __post_init__(self) -> None:
        _check_streams(self.streams)
        _check_positive("vocab", self.vocab)
        _check_positive("hidden", self.hidden)
        for written in self._writes():
            _check_disjoint(written, self._reads(), DecodeKernel.EMBED)
        all_done, x = self._writes()
        _check_disjoint(all_done, (x,), DecodeKernel.EMBED)

    def _reads(self) -> tuple[tuple[int, int], ...]:
        return (
            (self.state, self.streams * _STATE_BYTES),
            (self.table, self.vocab * self.hidden * _BF16_BYTES),
        )

    def _writes(self) -> tuple[tuple[int, int], ...]:
        return ((self.all_done, _DONE_BYTES), (self.x, self.streams * self.hidden * _FP32_BYTES))

    def launch_spec(self, image: AmdKernelImage) -> AmdCustomLaunchSpec:
        addresses = (self.state, self.all_done, self.table, self.x)
        kernargs = struct.pack("<4Q3I", *addresses, self.vocab, self.hidden, self.streams)
        reads, writes = self._reads(), self._writes()
        sizes = (self.streams, self.hidden)
        return _launch_spec(image, kernargs, self.streams, sizes, reads, writes, "embed")


@dataclass(frozen=True, slots=True)
class AttendArgs:
    """One layer's attention for each live stream at its own position; see ``attend``.

    The caches are BF16 ``[streams, slots, kv_heads, head_dim]``: slot ``position`` of each
    stream's caches is written, its slots ``0..position`` are read. A position outside
    [0, slots) writes nothing for that stream.
    """

    qkv: int  # FP32 [streams, (heads + 2 * kv_heads) * head_dim]: raw q, k, v from attn_in
    q_gain: int  # BF16 [head_dim]
    k_gain: int  # BF16 [head_dim]
    cos: int  # FP32 [slots, head_dim]
    sin: int  # FP32 [slots, head_dim]
    state: int  # int32 [streams, STATE_SIZE]
    k_cache: int  # BF16 [streams, slots, kv_heads, head_dim]
    v_cache: int  # BF16 [streams, slots, kv_heads, head_dim]
    o: int  # BF16 [streams, heads * head_dim]
    streams: int
    heads: int
    kv_heads: int
    head_dim: int
    slots: int
    eps: float

    def __post_init__(self) -> None:
        dim = self.head_dim
        if not (_ATTEND_MIN_HEAD_DIM <= dim <= ATTEND_MAX_HEAD_DIM and dim & (dim - 1) == 0):
            msg = (
                f"head_dim must be a power of two in [{_ATTEND_MIN_HEAD_DIM}, "
                f"{ATTEND_MAX_HEAD_DIM}], got {dim}"
            )
            raise ValueError(msg)
        _check_positive("heads", self.heads)
        _check_positive("kv_heads", self.kv_heads)
        if self.heads % self.kv_heads != 0:
            msg = f"{self.heads} query heads cannot share {self.kv_heads} KV heads evenly"
            raise ValueError(msg)
        if not 0 < self.slots <= ATTEND_MAX_SLOTS:
            msg = (
                f"slots must be in [1, {ATTEND_MAX_SLOTS}] (a score each in LDS), got {self.slots}"
            )
            raise ValueError(msg)
        _check_eps(self.eps)
        _check_streams(self.streams)
        _check_groups(self.streams * self.heads, "attend")
        # Each stream's cache starts a multiple of 16 bytes after the first (dim >= 8).
        why = "the kernel loads 16 bytes at a time"
        _check_aligned("k_cache", self.k_cache, _ALIGN, why)
        _check_aligned("v_cache", self.v_cache, _ALIGN, why)
        # Each cache is read where it is written, so it is exempt from its own read span (by
        # role, not by value: another buffer at the same address and size must still be
        # refused). The other cache's read span keeps the two caches apart.
        reads = self._reads()
        k_cache, v_cache, o = self._writes()
        own_k, own_v = len(reads) - 2, len(reads) - 1
        _check_disjoint(k_cache, reads[:own_k] + reads[own_v:], DecodeKernel.ATTEND)
        _check_disjoint(v_cache, reads[:own_v], DecodeKernel.ATTEND)
        _check_disjoint(o, reads, DecodeKernel.ATTEND)

    def _cache_bytes(self) -> int:
        return self.streams * self.slots * self.kv_heads * self.head_dim * _BF16_BYTES

    def _reads(self) -> tuple[tuple[int, int], ...]:
        dim, table = self.head_dim, self.slots * self.head_dim * _FP32_BYTES
        width = (self.heads + 2 * self.kv_heads) * dim
        return (
            (self.qkv, self.streams * width * _FP32_BYTES),
            (self.q_gain, dim * _BF16_BYTES),
            (self.k_gain, dim * _BF16_BYTES),
            (self.cos, table),
            (self.sin, table),
            (self.state, self.streams * _STATE_BYTES),
            (self.k_cache, self._cache_bytes()),  # the caches last: __post_init__ relies on it
            (self.v_cache, self._cache_bytes()),
        )

    def _writes(self) -> tuple[tuple[int, int], ...]:
        # The slots written depend on the states, so the whole of both caches is declared.
        return (
            (self.k_cache, self._cache_bytes()),
            (self.v_cache, self._cache_bytes()),
            (self.o, self.streams * self.heads * self.head_dim * _BF16_BYTES),
        )

    def launch_spec(self, image: AmdKernelImage) -> AmdCustomLaunchSpec:
        kernargs = struct.pack(
            "<9Q4I2f",
            self.qkv,
            self.q_gain,
            self.k_gain,
            self.cos,
            self.sin,
            self.state,
            self.k_cache,
            self.v_cache,
            self.o,
            self.heads,
            self.kv_heads,
            self.head_dim,
            self.slots,
            self.eps,
            1.0 / math.sqrt(self.head_dim),  # the reference's scale, rounded once to FP32
        )
        sizes = (self.streams, self.heads, self.slots)
        reads, writes = self._reads(), self._writes()
        groups = self.streams * self.heads
        return _launch_spec(image, kernargs, groups, sizes, reads, writes, "attend")


@dataclass(frozen=True, slots=True)
class FinishArgs:
    """Per live stream: ``token = argmax(logits)``; ``out[count] = token``; state advances.

    If the token is one of the first ``end_count`` ids in ``end_tokens``, the stream's done
    flag is set as well. A count outside [0, max_new) writes nothing for that stream.
    """

    logits: int  # FP32 [streams, vocab]
    state: int  # int32 [streams, STATE_SIZE], read and written
    out: int  # int32 [streams, max_new]
    end_tokens: int  # int32 [FINISH_MAX_END_TOKENS]
    streams: int
    vocab: int
    max_new: int
    end_count: int  # how many ids of end_tokens count; 0 never sets a done flag

    def __post_init__(self) -> None:
        _check_streams(self.streams)
        _check_positive("vocab", self.vocab)
        _check_positive("max_new", self.max_new)
        if not 0 <= self.end_count <= FINISH_MAX_END_TOKENS:
            msg = f"end_count must be in [0, {FINISH_MAX_END_TOKENS}], got {self.end_count}"
            raise ValueError(msg)
        why = "the kernel finds each stream's first 16-byte boundary in FP32 steps"
        _check_aligned("logits", self.logits, _FP32_BYTES, why)
        # state is read where it is written, so it is exempt from its own read span.
        logits, _, end_tokens = self._reads()
        state, out = self._writes()
        _check_disjoint(out, self._reads(), DecodeKernel.FINISH)
        _check_disjoint(state, (logits, end_tokens), DecodeKernel.FINISH)

    def _reads(self) -> tuple[tuple[int, int], ...]:
        return (
            (self.logits, self.streams * self.vocab * _FP32_BYTES),
            (self.state, self.streams * _STATE_BYTES),
            (self.end_tokens, FINISH_MAX_END_TOKENS * 4),
        )

    def _writes(self) -> tuple[tuple[int, int], ...]:
        return (
            (self.state, self.streams * _STATE_BYTES),
            (self.out, self.streams * self.max_new * 4),
        )

    def launch_spec(self, image: AmdKernelImage) -> AmdCustomLaunchSpec:
        addresses = (self.logits, self.state, self.out, self.end_tokens)
        kernargs = struct.pack("<4Q3I", *addresses, self.vocab, self.max_new, self.end_count)
        reads, writes = self._reads(), self._writes()
        sizes = (self.streams, self.vocab)
        return _launch_spec(image, kernargs, self.streams, sizes, reads, writes, "finish")


_Buffer = tuple[torch.Tensor, str, torch.dtype, tuple[int, ...]]


def _addresses(*buffers: _Buffer) -> tuple[int, ...]:
    """Check each buffer's dtype, shape and layout, then its device; return the addresses."""
    for tensor, name, dtype, shape in buffers:
        if tensor.dtype != dtype:
            msg = f"{name} must be {dtype}, got {tensor.dtype}"
            raise ValueError(msg)
        if tuple(tensor.shape) != shape:
            msg = f"{name} must have shape {shape}, got {tuple(tensor.shape)}"
            raise ValueError(msg)
        if not tensor.is_contiguous():
            msg = f"{name} must be contiguous"
            raise ValueError(msg)
    for tensor, name, _, _ in buffers:
        if tensor.device.type != "chestnut":
            msg = f"{name} must be on the chestnut device, got {tensor.device}"
            raise ValueError(msg)
    return tuple(tensor.data_ptr() for tensor, _, _, _ in buffers)


def _shape(tensor: torch.Tensor, dims: int) -> tuple[int, ...]:
    """Return the shape if it has ``dims`` dimensions, else zeros that its shape check refuses."""
    return tuple(tensor.shape) if tensor.dim() == dims else (0,) * dims


def _streams(state: torch.Tensor) -> int:
    """Return the stream count, the rows of ``state`` (int32 [streams, STATE_SIZE]), checked."""
    streams = state.shape[0] if state.dim() == 2 else 1  # noqa: PLR2004 - [streams, STATE_SIZE]
    _check_streams(streams)
    return streams


def _states(state: torch.Tensor, all_done: torch.Tensor, streams: int) -> tuple[_Buffer, _Buffer]:
    return (
        (state, "state", torch.int32, (streams, STATE_SIZE)),
        (all_done, "all_done", torch.int32, (1,)),
    )


def norm(  # noqa: PLR0913 - the kernel's buffers
    kernels: DecodeKernels,
    state: torch.Tensor,
    x: torch.Tensor,
    gain: torch.Tensor,
    h: torch.Tensor,
    *,
    eps: float,
    label: Norm,
) -> AmdCustomLaunchSpec:
    """``h[s] = gain * RMSNorm(x[s])`` rounded once to BF16, for every live stream.

    Reads int32 ``state`` [streams, STATE_SIZE] (the stream count is its row count), FP32
    ``x`` [streams, hidden] and BF16 ``gain`` [hidden]; writes BF16 ``h`` [streams, hidden],
    the operand the next weight launch reads. Like every launch here, it writes nothing for
    a stream whose done flag is set.
    """
    streams = _streams(state)
    (k,) = _shape(gain, 1)
    state_va, x_va, gain_va, h_va = _addresses(
        (state, "state", torch.int32, (streams, STATE_SIZE)),
        (x, "x", torch.float32, (streams, k)),
        (gain, "gain", torch.bfloat16, (k,)),
        (h, "h", torch.bfloat16, (streams, k)),
    )
    args = NormRowsArgs(
        state=state_va, x=x_va, gain=gain_va, h=h_va, streams=streams, k=k, eps=eps, label=label
    )
    return args.launch_spec(kernels.norm_rows)


def attn_in(  # noqa: PLR0913, PLR0917 - the kernel's buffers
    kernels: DecodeKernels,
    state: torch.Tensor,
    all_done: torch.Tensor,
    h: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    qkv: torch.Tensor,
) -> AmdCustomLaunchSpec:
    """``qkv[s] = [w_q h[s], w_k h[s], w_v h[s]]``: raw q, then k, then v, FP32.

    ``h`` BF16 [streams, hidden] (from ``norm``) is read; the BF16 [rows, hidden]
    projections are read in place, once for all streams; FP32 ``qkv`` [streams, q rows +
    2 * kv rows] is written. Like every weight launch, it reads no weight once int32
    ``all_done`` [1] is set, and writes no row of a stream whose flag in ``state`` is set.
    """
    streams = _streams(state)
    k, q_rows, kv_rows = _shape(h, 2)[1], _shape(w_q, 2)[0], _shape(w_k, 2)[0]
    state_va, done_va, h_va, q_va, k_va, v_va, out_va = _addresses(
        *_states(state, all_done, streams),
        (h, "h", torch.bfloat16, (streams, k)),
        (w_q, "w_q", torch.bfloat16, (q_rows, k)),
        (w_k, "w_k", torch.bfloat16, (kv_rows, k)),
        (w_v, "w_v", torch.bfloat16, (kv_rows, k)),
        (qkv, "qkv", torch.float32, (streams, q_rows + 2 * kv_rows)),
    )
    args = ProjectRowsArgs(
        state=state_va,
        all_done=done_va,
        h=h_va,
        matrices=(Rows(q_va, q_rows), Rows(k_va, kv_rows), Rows(v_va, kv_rows)),
        out=out_va,
        streams=streams,
        k=k,
        label="attn_in",
    )
    return args.launch_spec(kernels.project_rows)


def head(  # noqa: PLR0913, PLR0917 - the kernel's buffers
    kernels: DecodeKernels,
    state: torch.Tensor,
    all_done: torch.Tensor,
    h: torch.Tensor,
    embedding: torch.Tensor,
    logits: torch.Tensor,
) -> AmdCustomLaunchSpec:
    """``logits[s] = embedding h[s]``, the tied head after the final norm.

    Reads BF16 ``h`` [streams, hidden] and BF16 ``embedding`` [vocab, hidden]; writes FP32
    ``logits`` [streams, vocab].
    """
    streams = _streams(state)
    k, vocab = _shape(h, 2)[1], _shape(embedding, 2)[0]
    state_va, done_va, h_va, table_va, out_va = _addresses(
        *_states(state, all_done, streams),
        (h, "h", torch.bfloat16, (streams, k)),
        (embedding, "embedding", torch.bfloat16, (vocab, k)),
        (logits, "logits", torch.float32, (streams, vocab)),
    )
    args = ProjectRowsArgs(
        state=state_va,
        all_done=done_va,
        h=h_va,
        matrices=(Rows(table_va, vocab),),
        out=out_va,
        streams=streams,
        k=k,
        label="head",
    )
    return args.launch_spec(kernels.project_rows)


def mlp_in(  # noqa: PLR0913, PLR0917 - the kernel's buffers
    kernels: DecodeKernels,
    state: torch.Tensor,
    all_done: torch.Tensor,
    h: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    act: torch.Tensor,
) -> AmdCustomLaunchSpec:
    """``act[s] = silu(w_gate h[s]) * (w_up h[s])``, computed in FP32, rounded to BF16.

    Reads BF16 ``h`` [streams, hidden] and the BF16 [intermediate, hidden] matrices; writes
    BF16 ``act`` [streams, intermediate].
    """
    streams = _streams(state)
    k, n = _shape(h, 2)[1], _shape(w_gate, 2)[0]
    state_va, done_va, h_va, gate_va, up_va, act_va = _addresses(
        *_states(state, all_done, streams),
        (h, "h", torch.bfloat16, (streams, k)),
        (w_gate, "w_gate", torch.bfloat16, (n, k)),
        (w_up, "w_up", torch.bfloat16, (n, k)),
        (act, "act", torch.bfloat16, (streams, n)),
    )
    args = GatedRowsArgs(
        state=state_va,
        all_done=done_va,
        h=h_va,
        gate=gate_va,
        up=up_va,
        act=act_va,
        streams=streams,
        n=n,
        k=k,
    )
    return args.launch_spec(kernels.gated_rows)


def _residual(  # noqa: PLR0913, PLR0917 - the kernel's buffers, their names
    kernels: DecodeKernels,
    state: torch.Tensor,
    all_done: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    x: torch.Tensor,
    names: tuple[str, str],
    label: str,
) -> AmdCustomLaunchSpec:
    streams = _streams(state)
    k, n = _shape(v, 2)[1], _shape(w, 2)[0]
    state_va, done_va, v_va, w_va, x_va = _addresses(
        *_states(state, all_done, streams),
        (v, names[0], torch.bfloat16, (streams, k)),
        (w, names[1], torch.bfloat16, (n, k)),
        (x, "x", torch.float32, (streams, n)),
    )
    args = ResidualRowsArgs(
        state=state_va,
        all_done=done_va,
        v=v_va,
        w=w_va,
        x=x_va,
        streams=streams,
        n=n,
        k=k,
        label=label,
    )
    return args.launch_spec(kernels.residual_rows)


def attn_out(  # noqa: PLR0913, PLR0917 - the kernel's buffers
    kernels: DecodeKernels,
    state: torch.Tensor,
    all_done: torch.Tensor,
    o: torch.Tensor,
    w_o: torch.Tensor,
    x: torch.Tensor,
) -> AmdCustomLaunchSpec:
    """``x[s] += w_o o[s]`` in place, for every live stream.

    BF16 ``o`` [streams, heads * head_dim], BF16 ``w_o`` [hidden, heads * head_dim], FP32
    ``x`` [streams, hidden].
    """
    return _residual(kernels, state, all_done, o, w_o, x, ("o", "w_o"), "attn_out")


def mlp_out(  # noqa: PLR0913, PLR0917 - the kernel's buffers
    kernels: DecodeKernels,
    state: torch.Tensor,
    all_done: torch.Tensor,
    act: torch.Tensor,
    w_down: torch.Tensor,
    x: torch.Tensor,
) -> AmdCustomLaunchSpec:
    """``x[s] += w_down act[s]`` in place, for every live stream.

    BF16 ``act`` [streams, intermediate], BF16 ``w_down`` [hidden, intermediate], FP32 ``x``
    [streams, hidden].
    """
    return _residual(kernels, state, all_done, act, w_down, x, ("act", "w_down"), "mlp_out")


def embed(
    kernels: DecodeKernels,
    state: torch.Tensor,
    all_done: torch.Tensor,
    embedding: torch.Tensor,
    x: torch.Tensor,
) -> AmdCustomLaunchSpec:
    """``x[s] = embedding[token of s]`` as FP32; a token outside the table writes nothing.

    The first launch of a step: it also sets int32 ``all_done`` [1] to 1 when every
    stream's done flag in ``state`` [streams, STATE_SIZE] is set and to 0 otherwise, writing
    it only when that changes it. Reads BF16 ``embedding`` [vocab, hidden]; writes FP32
    ``x`` [streams, hidden].
    """
    streams = _streams(state)
    vocab, hidden = _shape(embedding, 2)
    state_va, done_va, table_va, x_va = _addresses(
        *_states(state, all_done, streams),
        (embedding, "embedding", torch.bfloat16, (vocab, hidden)),
        (x, "x", torch.float32, (streams, hidden)),
    )
    args = EmbedArgs(
        state=state_va,
        all_done=done_va,
        table=table_va,
        x=x_va,
        streams=streams,
        vocab=vocab,
        hidden=hidden,
    )
    return args.launch_spec(kernels.embed)


def attend(  # noqa: PLR0913, PLR0917 - the kernel's buffers
    kernels: DecodeKernels,
    qkv: torch.Tensor,
    q_gain: torch.Tensor,
    k_gain: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    state: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    o: torch.Tensor,
    *,
    eps: float,
) -> AmdCustomLaunchSpec:
    """Attention for each stream's token at its own position, written to ``o``, one layer.

    Reads FP32 ``qkv`` [streams, (heads + 2 kv_heads) * head_dim] (raw q, k, v from
    ``attn_in``), BF16 ``q_gain`` and ``k_gain`` [head_dim] (``q_norm`` and ``k_norm``
    weights), FP32 ``cos`` and ``sin`` [slots, head_dim] (``rope_tables``) and int32
    ``state`` [streams, STATE_SIZE]; writes slot ``position[s]`` of stream ``s``'s BF16
    ``k_cache`` and ``v_cache`` [streams, slots, kv_heads, head_dim], reads that stream's
    slots before it, and writes BF16 ``o`` [streams, heads * head_dim]. Sizes come from the
    shapes: streams from ``state``, head_dim from the gains, slots and kv_heads from
    ``k_cache``, heads from ``o``.
    """
    streams = _streams(state)
    (dim,) = _shape(q_gain, 1)
    _, slots, kv_heads, _ = _shape(k_cache, 4)
    heads = o.shape[1] // dim if dim > 0 and o.dim() == 2 else 0  # noqa: PLR2004 - [streams, width]
    cache = (streams, slots, kv_heads, dim)
    addresses = _addresses(
        (qkv, "qkv", torch.float32, (streams, (heads + 2 * kv_heads) * dim)),
        (q_gain, "q_gain", torch.bfloat16, (dim,)),
        (k_gain, "k_gain", torch.bfloat16, (dim,)),
        (cos, "cos", torch.float32, (slots, dim)),
        (sin, "sin", torch.float32, (slots, dim)),
        (state, "state", torch.int32, (streams, STATE_SIZE)),
        (k_cache, "k_cache", torch.bfloat16, cache),
        (v_cache, "v_cache", torch.bfloat16, cache),
        (o, "o", torch.bfloat16, (streams, heads * dim)),
    )
    args = AttendArgs(
        *addresses,
        streams=streams,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=dim,
        slots=slots,
        eps=eps,
    )
    return args.launch_spec(kernels.attend)


def finish(  # noqa: PLR0913 - the kernel's buffers
    kernels: DecodeKernels,
    logits: torch.Tensor,
    state: torch.Tensor,
    out: torch.Tensor,
    end_tokens: torch.Tensor,
    *,
    end_count: int,
) -> AmdCustomLaunchSpec:
    """Per live stream: ``token = argmax(logits[s])``, ``out[s][count] = token``, advance.

    Reads FP32 ``logits`` [streams, vocab]; reads and writes int32 ``state`` [streams,
    STATE_SIZE]; writes one element of each live stream's row of int32 ``out`` [streams,
    max_new]. Ties go to the lowest index and NaN wins, as ``torch.argmax`` does. If the
    token is one of the first ``end_count`` (at most FINISH_MAX_END_TOKENS) ids of int32
    ``end_tokens`` [FINISH_MAX_END_TOKENS], the stream's done flag is set too. A count
    outside [0, max_new) writes nothing for that stream.
    """
    streams = _streams(state)
    vocab = _shape(logits, 2)[1]
    max_new = _shape(out, 2)[1]
    logits_va, state_va, out_va, end_va = _addresses(
        (logits, "logits", torch.float32, (streams, vocab)),
        (state, "state", torch.int32, (streams, STATE_SIZE)),
        (out, "out", torch.int32, (streams, max_new)),
        (end_tokens, "end_tokens", torch.int32, (FINISH_MAX_END_TOKENS,)),
    )
    args = FinishArgs(
        logits=logits_va,
        state=state_va,
        out=out_va,
        end_tokens=end_va,
        streams=streams,
        vocab=vocab,
        max_new=max_new,
        end_count=end_count,
    )
    return args.launch_spec(kernels.finish)
