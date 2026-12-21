// gemm_f32_plain: C = A @ B in float32, one thread per element of C, no shared memory, no tricks. Slow on purpose: it is
// the reference the other kernels are checked against on the card.
// Layout: all row-major and contiguous. A is M x K (A[m*K + k]), B is K x N (B[k*N + n]), C is M x N (C[m*N + n]).
// Launch: block (16,16,1), grid (ceil(N/16), ceil(M/16), 1). Any M, N, K >= 1 (guarded).
extern "C" __global__ void __launch_bounds__(256)
gemm_f32_plain(float* __restrict__ C, const float* __restrict__ A, const float* __restrict__ B, int M, int N, int K) {
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  int m = blockIdx.y * blockDim.y + threadIdx.y;
  if (m >= M || n >= N) return;
  float acc = 0.0f;
  for (int k = 0; k < K; ++k) acc += A[(long)m * K + k] * B[(long)k * N + n];
  C[(long)m * N + n] = acc;
}
