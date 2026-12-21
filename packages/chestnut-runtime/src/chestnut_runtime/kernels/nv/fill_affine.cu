// fill_affine: out[i] = i * 3 + 7 (uint32) for i < n. The first kernel to run on the card: every element is a value only this
// kernel could have written, so the host can check all of them after reading `out` back from card memory.
// Launch: block (256,1,1), grid (ceil(n/256),1,1). Any n >= 1; the guard makes the tail block safe.
extern "C" __global__ void __launch_bounds__(256) fill_affine(unsigned int* __restrict__ out, unsigned int n) {
  unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = i * 3u + 7u;
}
