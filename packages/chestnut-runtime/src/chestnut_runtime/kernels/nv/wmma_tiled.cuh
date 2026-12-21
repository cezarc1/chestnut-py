// Body of gemm_f16_wmma_tiled.cu and gemm_bf16_wmma_tiled.cu: the same contract as wmma_simple.cuh, tiled for speed.
// The includer defines ELEM (half or __nv_bfloat16), TO_ELEM (float -> ELEM) and KNAME (the entry symbol).
//
// Layout (same as the simple kernel, matching mamf-finder.py's torch.mm(A, B) with B = randn(n, k).t()):
//   A  is M x K row-major (A[m*K + k]); Bt is N x K row-major (B = Bt^T, K x N column-major); C is M x N row-major.
//   C[m*N + n] = sum_k A[m*K + k] * Bt[n*K + k], accumulated in float32, stored as ELEM.
// Requires M % 128 == 0, N % 128 == 0, K % 32 == 0, and A, Bt, C 16-byte aligned (cp.async and the vector store are 16 bytes).
// Launch: block (256,1,1), grid (N/128, M/128, 1). Static shared memory 40960 bytes (no dynamic shared memory).
//
// What changed against the simple kernel, and why:
//  - 128x128 tile of C per block (256 threads = 8 warps, each warp 64x32 = 4x2 wmma tiles) instead of 16x16 per warp:
//    each element loaded from card memory is reused 128 times from shared memory instead of once from global memory.
//  - Operands staged in shared memory with cp.async (sm_80+ asynchronous copy, 16 bytes per instruction), two stages:
//    the copy of the next 32-wide K slice overlaps the tensor-core work on the current one.
//  - Rows padded by 8 elements (80 bytes per row) so the wmma loads from shared memory spread over the banks.
//  - Epilogue writes 8 output elements per lane as one 16-byte store.
// Still far simpler than NVIDIA's library kernels (no ldmatrix/mma.sync hand scheduling, no swizzled layouts, no
// split-K, no tuning per shape), so it will be slower than cuBLAS by an amount only the card can tell.
#include <mma.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
using namespace nvcuda;

#define BM 128
#define BN 128
#define BK 32
#define PAD 8
#define LDS (BK + PAD)                        // shared row stride in elements: 40 (80 bytes)
#define STAGE_ELEMS (BM * LDS)                // one operand, one stage: 5120 elements = 10240 bytes
#define SMEM_BYTES (4 * STAGE_ELEMS * 2)      // A and Bt, two stages each: 40960 bytes

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  unsigned s = (unsigned)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(__cvta_generic_to_global(gmem)));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

extern "C" __global__ void __launch_bounds__(256)
KNAME(ELEM* __restrict__ C, const ELEM* __restrict__ A, const ELEM* __restrict__ Bt, int M, int N, int K) {
  __shared__ __align__(128) unsigned char smem[SMEM_BYTES];
  ELEM* As = reinterpret_cast<ELEM*>(smem);                    // [2][BM][LDS]
  ELEM* Bs = As + 2 * STAGE_ELEMS;                             // [2][BN][LDS]
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int wm = warp / 4, wn = warp % 4;                      // warp grid 2 x 4: rows wm*64.., cols wn*32..
  const int tm = blockIdx.y * BM, tn = blockIdx.x * BN;
  const ELEM* Ablk = A + (long)tm * K;
  const ELEM* Bblk = Bt + (long)tn * K;

  // one K slice = 128 rows x 32 elements per operand = 512 chunks of 16 bytes; each thread copies chunks tid and tid+256
  auto load_stage = [&](int stage, int k0) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      int c = tid + r * 256, row = c / 4, col = (c % 4) * 8;
      cp_async16(As + stage * STAGE_ELEMS + row * LDS + col, Ablk + (long)row * K + k0 + col);
      cp_async16(Bs + stage * STAGE_ELEMS + row * LDS + col, Bblk + (long)row * K + k0 + col);
    }
  };

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][2];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

  const int KT = K / BK;
  load_stage(0, 0);
  cp_async_commit();
  for (int kt = 0; kt < KT; ++kt) {
    if (kt + 1 < KT) { load_stage((kt + 1) & 1, (kt + 1) * BK); cp_async_commit(); cp_async_wait<1>(); }
    else cp_async_wait<0>();
    __syncthreads();                                           // slice kt is in shared memory for every thread
    const ELEM* as = As + (kt & 1) * STAGE_ELEMS;
    const ELEM* bs = Bs + (kt & 1) * STAGE_ELEMS;
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, ELEM, wmma::row_major> a[4];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, ELEM, wmma::col_major> b[2];
#pragma unroll
      for (int i = 0; i < 4; ++i) wmma::load_matrix_sync(a[i], as + (wm * 64 + i * 16) * LDS + kk, LDS);
#pragma unroll
      for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], bs + (wn * 32 + j * 16) * LDS + kk, LDS);
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
    }
    __syncthreads();                                           // everyone is done reading this stage before it is refilled
  }

  // epilogue: shared memory is free now; each warp stages one 16x16 float tile at a time in its own 1 KB scratch
  float* scratch = reinterpret_cast<float*>(smem) + warp * 256;
  const int r = lane / 2, c0 = (lane % 2) * 8;
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      wmma::store_matrix_sync(scratch, acc[i][j], 16, wmma::mem_row_major);
      __syncwarp();
      __align__(16) ELEM out[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) out[e] = TO_ELEM(scratch[r * 16 + c0 + e]);
      long m = tm + wm * 64 + i * 16 + r, n = tn + wn * 32 + j * 16 + c0;
      *reinterpret_cast<uint4*>(C + m * N + n) = *reinterpret_cast<const uint4*>(out);
      __syncwarp();
    }
}
