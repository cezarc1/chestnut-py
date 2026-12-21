// Shared by the transfer kernels (xfer_pattern_fill.cu, xfer_pattern_check.cu, xfer_pattern_hostcheck.cu).
// The pattern a transfer test moves: 32-bit word number g (g = base + i, counted from the start of the whole transfer) is
//   word(g, seed) = mix32(g ^ mix32(seed ^ 0x9E3779B9))          mix32 = "lowbias32", 32-bit wrapping
// mix32 is a bijection, so for one seed every word of a 16 GiB range is different: a block that lands at the wrong offset,
// a stale slot, or a repeated round cannot pass a word-for-word compare. reference.xfer_pattern() is the NumPy twin.
#pragma once
__host__ __device__ __forceinline__ unsigned int xfer_mix32(unsigned int x) {
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
  return x;
}
__host__ __device__ __forceinline__ unsigned int xfer_word(unsigned int g, unsigned int seed) {
  return xfer_mix32(g ^ xfer_mix32(seed ^ 0x9E3779B9u));
}
