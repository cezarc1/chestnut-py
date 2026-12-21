// gemm_f16_wmma: fp16 inputs, fp32 accumulate, fp16 C. Body and layout contract in wmma_simple.cuh.
#define ELEM half
#define TO_ELEM(x) __float2half(x)
#define KNAME gemm_f16_wmma
#include "wmma_simple.cuh"
