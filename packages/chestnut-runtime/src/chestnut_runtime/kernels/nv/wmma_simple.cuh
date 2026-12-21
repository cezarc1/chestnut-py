// Body of gemm_f16_wmma.cu and gemm_bf16_wmma.cu: tensor-core matrix multiply through the documented nvcuda::wmma interface (mma.h), the simplest form:
// one warp per block computes one 16x16 tile of C, stepping K by 16. Accumulates in float32, stores C in the input type.
//
// Layout (chosen to match mamf-finder.py, which calls torch.mm(A, B) with B = randn(n, k).t()):
//   A  is M x K, row-major:            A[m*K + k]
//   Bt is N x K, row-major, i.e. B = Bt^T is K x N column-major:  B[k][n] = Bt[n*K + k]
//   C  is M x N, row-major:            C[m*N + n] = sum_k A[m][k] * Bt[n][k]
// Requires M, N, K multiples of 16, pointers 32-byte aligned (wmma load/store need 256-bit aligned pointers and ldm multiple of 8).
// Launch: block (32,1,1), grid (N/16, M/16, 1).
#include <mma.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
using namespace nvcuda;

// The includer defines ELEM (half or __nv_bfloat16), TO_ELEM (float -> ELEM) and KNAME (the entry symbol).

extern "C" __global__ void __launch_bounds__(32)
KNAME(ELEM* __restrict__ C, const ELEM* __restrict__ A, const ELEM* __restrict__ Bt, int M, int N, int K) {
  __shared__ __align__(32) float stage[16 * 16];
  const int tm = blockIdx.y * 16, tn = blockIdx.x * 16;
  wmma::fragment<wmma::matrix_a, 16, 16, 16, ELEM, wmma::row_major> a;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, ELEM, wmma::col_major> b;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 0.0f);
  for (int k = 0; k < K; k += 16) {
    wmma::load_matrix_sync(a, A + (long)tm * K + k, K);   // 16 rows of A starting at (tm, k), row stride K
    wmma::load_matrix_sync(b, Bt + (long)tn * K + k, K);  // col-major B tile at (k, tn): column n is row n of Bt
    wmma::mma_sync(acc, a, b, acc);
  }
  // the float accumulator cannot be stored as ELEM directly; stage through shared memory and convert
  wmma::store_matrix_sync(stage, acc, 16, wmma::mem_row_major);
  __syncwarp();
  for (int i = threadIdx.x; i < 256; i += 32) C[(long)(tm + i / 16) * N + tn + i % 16] = TO_ELEM(stage[i]);
}
