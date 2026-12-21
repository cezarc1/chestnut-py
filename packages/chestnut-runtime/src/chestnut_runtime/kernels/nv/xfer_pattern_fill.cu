// xfer_pattern_fill: out[i] = xfer_word(base + i, seed) for i < n (uint32). Makes the source of a download test on the card.
// Launch: block (256,1,1), grid ((n+255)/256,1,1). n < 2**32; base + i wraps at 2**32 (a transfer test stays below 16 GiB).
#include "xfer_pattern.cuh"
extern "C" __global__ void __launch_bounds__(256) xfer_pattern_fill(unsigned int* __restrict__ out, unsigned int n,
                                                                    unsigned int seed, unsigned int base) {
  unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = xfer_word(base + i, seed);
}
