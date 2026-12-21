// xfer_pattern_check: compares data[i] with xfer_word(base + i, seed) for i < n and reports into result[0..1]:
//   result[0] += number of words that differ        (the host sets it to 0 before the launch)
//   result[1]  = min(result[1], first index that differs)   (the host sets it to 0xFFFFFFFF before the launch)
// So an upload is verified in full on the card and only 8 bytes come back over USB.
// Launch: block (256,1,1), grid ((n+255)/256,1,1). n < 2**32.
#include "xfer_pattern.cuh"
extern "C" __global__ void __launch_bounds__(256) xfer_pattern_check(const unsigned int* __restrict__ data,
                                                                     unsigned int* __restrict__ result, unsigned int n,
                                                                     unsigned int seed, unsigned int base) {
  unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && data[i] != xfer_word(base + i, seed)) {
    atomicAdd(&result[0], 1u);
    atomicMin(&result[1], i);
  }
}
