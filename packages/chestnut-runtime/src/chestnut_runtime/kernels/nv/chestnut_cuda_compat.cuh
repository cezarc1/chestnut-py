// chestnut_cuda_compat.cuh: lets nvcc (sm_89) compile the AMD kernel text Chestnut builds for the
// generic, reduce, FP32 matmul, elementwise (and elementwise-spec), sort, scan, compact, im2col and
// scatter kernels, unchanged: their thread identity, barriers and fences, attributes, the OCML math
// the generic kernel declares, and scatter's one atomic store (below). nv_kernels.amd_kernel puts
// one #include of this file before that text; kernels/chestnut_common.hip.h is found through -I.
//
// nvcc SILENTLY ignores a name it does not know inside __attribute__((...)): no warning, no error.
// That is why every attribute those kernels use is mapped here, and why a test inspects each
// compiled kernel (its launch bound, its shared memory, its parameter records). Unmapped, the
// kernel would still compile, and be wrong:
//   amdgpu_flat_work_group_size  the launch bound would be lost (no EIATTR_MAX_THREADS);
//   ext_vector_type(N)           a vector typedef becomes a scalar; not mappable by a macro, and
//                                the matrix-core kernels (wmma_matmul, gemv, rows_matmul) use it.
// What nvcc already reads as HIP's clang does: __attribute__((global)), ((device, ...)),
// ((shared, aligned(16))), __builtin_bit_cast and the __builtin_* float functions these kernels
// call, and a struct passed by value as a kernel's parameter.
//
// Not mapped, so a kernel that uses one fails to compile, loudly: the gfx12 matrix and lane
// builtins (__builtin_amdgcn_wmma_*, mbcnt_*, ds_bpermute), __builtin_nontemporal_load, and the
// 16-bit floats __bf16, __fp16 and _Float16 (nvcc's device code generation stops with "unsupported
// float variant"). The FP16 branches of the elementwise text are #if'd out for FP32 kernels.
//
// Not mappable: chestnut_common.hip.h's "#pragma clang fp contract(off)". nvcc warns (#20199-D)
// and ignores it, and contracts a * b + c to one FMA by default. Its only use,
// chestnut_neumaier_add, has no multiply, so nothing changes there; results elsewhere may differ
// from AMD's in the last bit, as exp, log, sin and cos from CUDA's library do.
#pragma once

// -- thread identity ------------------------------------------------------------------------------
// An AMD workgroup is a CUDA block and a work-item a thread. The kernels use x only, and hard-code
// their block size (64 or 256) in their index arithmetic: a launch must use exactly that size,
// with AMD's thread count divided by it as the grid (nv_launch.amd_geometry).
#define __builtin_amdgcn_workitem_id_x() (threadIdx.x)
#define __builtin_amdgcn_workgroup_id_x() (blockIdx.x)

// -- barriers and fences --------------------------------------------------------------------------
#define __builtin_amdgcn_s_barrier() __syncthreads()
// AMD's fence takes an order and a scope; CUDA's fences are full fences (at least as strong as
// any order), so only the scope is mapped. chestnut_common.hip.h uses "workgroup" (beside its
// barrier) and "agent" (the device); any other scope gets the strongest, the system's.
__device__ __forceinline__ void chestnut_cuda_fence(const char* scope) {
  if (scope[0] == 'w') {
    __threadfence_block();
  } else if (scope[0] == 'a') {
    __threadfence();
  } else {
    __threadfence_system();
  }
}
#define __builtin_amdgcn_fence(order, scope) chestnut_cuda_fence(scope)

// -- atomic stores --------------------------------------------------------------------------------
// The scatter kernels flag an out-of-range index with
//   __atomic_store_n(reinterpret_cast<unsigned int*>(args.error_va), 1U, __ATOMIC_RELAXED);
// and nvcc refuses the GCC builtin in device code ("calling a __host__ function
// __atomic_store_4 from a __global__ function"). What the kernels rely on it for is only this:
// any number of threads, in any blocks, store the same 1 to one 32-bit error word; RELAXED orders
// nothing else, and the host reads the word only after the launch's completion. The data the
// kernels write is not touched by it: thread 0 of each block applies its chunk's updates one
// after another, in index order. So any single, untorn 32-bit store of the value gives the same
// result: CUDA's atomicExch (its old value unused). Only that case is mapped: another order, or a
// word that is not an unsigned int, does not compile.
template <int Order>
__device__ __forceinline__ void chestnut_cuda_atomic_store(unsigned int* word, unsigned int value) {
  static_assert(Order == __ATOMIC_RELAXED, "only __ATOMIC_RELAXED stores are mapped");
  atomicExch(word, value);
}
#define __atomic_store_n(word, value, order) chestnut_cuda_atomic_store<(order)>((word), (value))

// -- attributes inside __attribute__((...)) -------------------------------------------------------
// global, amdgpu_flat_work_group_size(lo, hi) becomes global, launch_bounds(hi): what
// __launch_bounds__(hi) expands to. The cubin then carries EIATTR_MAX_THREADS = (hi, 1, 1), which
// the launch refuses a larger block by. CUDA has no lower bound, so lo (equal to hi in every one
// of these kernels) is dropped.
#define amdgpu_flat_work_group_size(lo, hi) launch_bounds(hi)
// AMD's global address space; a CUDA pointer to global memory is a generic pointer.
#define address_space(n)

// -- OCML math ------------------------------------------------------------------------------------
// The generic kernel declares these itself (extern "C" __attribute__((device)) float
// __ocml_asin_f32(float);) and AMD links them from its device library; that declaration stays a
// valid redeclaration of the definitions here. CUDA's functions round differently, by an ulp or two.
extern "C" __device__ __forceinline__ float __ocml_asin_f32(float x) { return asinf(x); }
extern "C" __device__ __forceinline__ float __ocml_acos_f32(float x) { return acosf(x); }
extern "C" __device__ __forceinline__ float __ocml_atan_f32(float x) { return atanf(x); }
extern "C" __device__ __forceinline__ float __ocml_atan2_f32(float y, float x) {
  return atan2f(y, x);
}
