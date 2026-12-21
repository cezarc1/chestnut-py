// Copyright (c) 2026 chestnut-py contributors
// SPDX-License-Identifier: MIT

#ifndef CHESTNUT_COMMON_HIP_H_
#define CHESTNUT_COMMON_HIP_H_

static __attribute__((device, always_inline, unused)) inline void chestnut_sync_wg() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}

static __attribute__((device, always_inline, unused)) inline void chestnut_sync_wg_global() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

static __attribute__((device, always_inline, unused)) inline unsigned char chestnut_to_u8(float r) {
  if (__builtin_isnan(r) || r <= -0x1.0p63f) {
    return 0U;
  }
  if (r >= 0x1.0p63f) {
    return 255U;
  }
  return static_cast<unsigned char>(static_cast<unsigned long long>(static_cast<long long>(r)));
}

static __attribute__((device, always_inline, unused)) inline unsigned char chestnut_to_u8(
    long long r) {
  return static_cast<unsigned char>(static_cast<unsigned long long>(r));
}

static __attribute__((device, always_inline, unused)) inline int chestnut_to_i32(float r) {
  if (__builtin_isnan(r)) {
    return 0;
  }
  if (r <= -2147483648.0f) {
    return -2147483647 - 1;
  }
  if (r >= 2147483648.0f) {
    return 2147483647;
  }
  return static_cast<int>(r);
}

static __attribute__((device, always_inline, unused)) inline int chestnut_to_i32(long long r) {
  return static_cast<int>(static_cast<unsigned int>(static_cast<unsigned long long>(r)));
}

static __attribute__((device, always_inline, unused)) inline long long chestnut_to_i64(float r) {
  if (__builtin_isnan(r)) {
    return 0LL;
  }
  if (r <= -0x1.0p63f) {
    return -9223372036854775807LL - 1LL;
  }
  if (r >= 0x1.0p63f) {
    return 9223372036854775807LL;
  }
  return static_cast<long long>(r);
}

static __attribute__((device, always_inline, unused)) inline long long chestnut_to_i64(
    long long r) {
  return r;
}

static __attribute__((device, always_inline, unused)) inline long long chestnut_i64_add(
    long long a, long long b) {
  return static_cast<long long>(static_cast<unsigned long long>(a) +
                                static_cast<unsigned long long>(b));
}

static __attribute__((device, always_inline, unused)) inline long long chestnut_i64_mul(
    long long a, long long b) {
  return static_cast<long long>(static_cast<unsigned long long>(a) *
                                static_cast<unsigned long long>(b));
}

static __attribute__((device, always_inline, unused)) inline void chestnut_neumaier_add(float& s,
                                                                                        float& c,
                                                                                        float x) {
#pragma clang fp contract(off)
  const float t = s + x;
  if (__builtin_isfinite(t)) {
    const float diff = (__builtin_fabsf(s) >= __builtin_fabsf(x)) ? ((s - t) + x) : ((x - t) + s);
    c += diff;
  }
  s = t;
}

static __attribute__((device, always_inline, unused)) inline unsigned long long chestnut_splitmix64(
    unsigned long long x) {
  x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31U);
}

#endif  // CHESTNUT_COMMON_HIP_H_
