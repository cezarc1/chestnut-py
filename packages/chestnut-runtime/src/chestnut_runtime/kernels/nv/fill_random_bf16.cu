// fill_random_bf16: n bf16 values, uniform in [-1, 1) in steps of 2**-7, from (index, seed). Body in fill_random.cuh.
#define ELEM __nv_bfloat16
#define TO_ELEM(x) __float2bfloat16(x)
#define SHIFT 24
#define HALFRANGE 128
#define KNAME fill_random_bf16
#include "fill_random.cuh"
