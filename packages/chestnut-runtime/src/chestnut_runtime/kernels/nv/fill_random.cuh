// Body of fill_random_f16.cu and fill_random_bf16.cu: fill n elements with deterministic pseudo-random values, so benchmark
// operands are made on the card instead of uploaded. Stateless: element i depends only on (i, seed).
//
//   h = mix(i ^ mix(seed ^ 0x9E3779B9))      mix = "lowbias32" (xor-shift / multiply, 32-bit, wrapping)
//   f16 : value = (int(h >> 21) - 1024) / 1024    -> 2048 equally spaced values in [-1, 1), step 2**-10
//   bf16: value = (int(h >> 24) -  128) /  128    ->  256 equally spaced values in [-1, 1), step 2**-7
// Each value is exactly representable in the output type, so there is no rounding step: the CPU reference in reference.py
// (expected_fill_random) reproduces it bit for bit. Uniform in [-1, 1); zero has probability 1/2048 (f16) or 1/256 (bf16).
// Layout: out[i] for 0 <= i < n, contiguous. For an M x K row-major operand element (m, k) is i = m*K + k.
// Launch: block (256,1,1), grid ((n+255)/256,1,1). n < 2**32 (index is 32-bit; 16384 x 16384 = 2**28 is fine).
// The includer defines ELEM, KNAME, SHIFT (21 or 24), HALFRANGE (1024 or 128) and TO_ELEM (float -> ELEM, exact here).
#include <cuda_fp16.h>
#include <cuda_bf16.h>

__host__ __device__ __forceinline__ unsigned int mix32(unsigned int x) {
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
  return x;
}

// one element; __host__ too so build/fill_random_hostcheck.cu can run this exact code on the CPU (see check.sh)
__host__ __device__ __forceinline__ ELEM fill_random_value(unsigned int i, unsigned int seed) {
  unsigned int h = mix32(i ^ mix32(seed ^ 0x9E3779B9u));
  int q = (int)(h >> SHIFT) - HALFRANGE;
  return TO_ELEM((float)q / (float)HALFRANGE);
}

extern "C" __global__ void __launch_bounds__(256) KNAME(ELEM* __restrict__ out, unsigned int n, unsigned int seed) {
  unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = fill_random_value(i, seed);
}
