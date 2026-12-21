// gemm_bf16_wmma: bf16 inputs, fp32 accumulate, bf16 C (mamf-finder.py's default --dtype). Body and layout in wmma_simple.cuh.
#define ELEM __nv_bfloat16
#define TO_ELEM(x) __float2bfloat16(x)
#define KNAME gemm_bf16_wmma
#include "wmma_simple.cuh"
