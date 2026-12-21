// fill_random_f16: n fp16 values, uniform in [-1, 1) in steps of 2**-10, from (index, seed). Body in fill_random.cuh.
#define ELEM half
#define TO_ELEM(x) __float2half(x)
#define SHIFT 21
#define HALFRANGE 1024
#define KNAME fill_random_f16
#include "fill_random.cuh"
