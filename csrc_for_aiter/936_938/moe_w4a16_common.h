// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
//
// Shared W4A16 MoE parameter types and low-level device primitives used by both
// moe_w4a16_decode.h (family=0) and moe_w4a16_wasp.h (family=3).
#pragma once

#include <ATen/hip/HIPContext.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "moe_channel_mode.h"
#include "moe_wna16_utils.h"

#ifndef DIVIDE
#define DIVIDE(x, size) (((x) + (size) - 1) / (size))
#endif

enum class W4A16Epilogue { Up, UpSilu, DownWeighted };

template <typename T>
struct GemmParams_w4a16
{
    GemmParams_w4a16(const T *ptr_A,
                     const uint32_t *ptr_B0,
                     T *ptr_C,
                     uint32_t *ptr_B_zeros,
                     T *ptr_B_scale,
                     const float *topk_weights,
                     const int32_t *sorted_token_ids,
                     const int32_t *expert_ids,
                     const int32_t num_tokens_post_pad,
                     const int32_t *num_tokens_post_pad_ptr,
                     uint32_t size_m,
                     uint32_t size_n,
                     uint32_t size_k,
                     uint32_t sorted_token_lens,
                     uint32_t top_k,
                     uint32_t delta,
                     bool is_marlin,
                     uint32_t real_topk = 0)
        : ptr_A(ptr_A),
          ptr_B0(ptr_B0),
          ptr_C(ptr_C),
          ptr_B_zeros(ptr_B_zeros),
          ptr_B_scale(ptr_B_scale),
          topk_weights(topk_weights),
          sorted_token_ids(sorted_token_ids),
          expert_ids(expert_ids),
          num_tokens_post_pad(num_tokens_post_pad),
          num_tokens_post_pad_ptr(num_tokens_post_pad_ptr),
          size_m(size_m),
          size_n(size_n),
          size_k(size_k),
          sorted_token_lens(sorted_token_lens),
          top_k(top_k),
          real_topk(real_topk == 0 ? top_k : real_topk),
          delta(delta),
          is_marlin(is_marlin)
    {
    }

    const T *ptr_A;                         // input
    const uint32_t *ptr_B0;                 // weight
    T *ptr_C;                               // output
    uint32_t *ptr_B_zeros;                  // unused (symmetric zero-point = 8)
    T *ptr_B_scale;                         // weight scale
    const float *topk_weights;              // topk weights (GEMM2 only)
    const int32_t *sorted_token_ids;        // sorted token ids
    const int32_t *expert_ids;              // expert ids
    const int32_t num_tokens_post_pad;      // num tokens after padding
    const int32_t *num_tokens_post_pad_ptr; // device pointer to num tokens after padding
    uint32_t size_m;                        // input size m
    uint32_t size_n;                        // output size n
    uint32_t size_k;                        // input size k
    uint32_t sorted_token_lens;             // sorted token length
    uint32_t top_k;                         // gemm1: real_topk; gemm2: 1
    uint32_t real_topk;                     // original top_k (needed by CK sorting in GEMM2)
    uint32_t delta;                         // delta
    bool is_marlin;                         // whether marlin weight layout is used
};

// The unfused twin also describes the epilogue: a nonzero twin means the C
// buffer holds half of GEMM1's output columns (fused silu_and_mul).
template <typename T>
struct W4A16Mode
{
    int id;
    int unfused_mode;
    void (*launch)(const GemmParams_w4a16<T> &);
};

namespace w4a16_common
{

using f32x2 = __attribute__((__vector_size__(2 * sizeof(float)))) float;
using f32x4 = __attribute__((__vector_size__(4 * sizeof(float)))) float;
using i32x2 = __attribute__((__vector_size__(2 * sizeof(int)))) int;
using i32x4 = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using u32x2 = __attribute__((__vector_size__(2 * sizeof(uint32_t)))) uint32_t;

constexpr int BK = 128; // K per pipeline step (standard)

// Scale group (inside its 128-K step) of lane group lk: the shuffled scale of group j of step s
// is at j * steps + s (w4a16_marlin_scale), so a lane group reads scales of consecutive steps.
template <int GS>
__device__ __forceinline__ int scale_lane_group(int lk)
{
    static_assert(GS == 32 || GS == 128, "W4A16 group size along K");
    return GS == 32 ? lk : 0;
}

// Barrier that only waits for LDS traffic. __syncthreads() also drains vmcnt, which would
// serialize global prefetches issued right before it.
__device__ __forceinline__ void lds_barrier()
{
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

__device__ __forceinline__ __amdgpu_buffer_rsrc_t make_rsrc(const void *ptr)
{
    return __builtin_hcu_make_buffer_rsrc(const_cast<void *>(ptr), (short)0, 0x7fffffff, 0x00020000);
}

template <typename T>
__device__ __forceinline__ f32x4 mmac(i32x2 a, i32x2 b, f32x4 c)
{
    if constexpr (std::is_same_v<T, __hip_bfloat16>)
    {
        return __builtin_hcu_mmac_f32_16x16x16_bf16(
            __builtin_bit_cast(vec4_bf16, a), __builtin_bit_cast(vec4_bf16, b), c);
    }
    else
    {
        return __builtin_hcu_mmac_f32_16x16x16_f16(
            __builtin_bit_cast(vec4_fp16, a), __builtin_bit_cast(vec4_fp16, b), c);
    }
}

template <int BYTE>
__device__ __forceinline__ float cvt_ubyte(uint32_t x)
{
    float r;
    if constexpr (BYTE == 0)
        asm("v_cvt_f32_ubyte0 %0, %1" : "=v"(r) : "v"(x));
    else if constexpr (BYTE == 1)
        asm("v_cvt_f32_ubyte1 %0, %1" : "=v"(r) : "v"(x));
    else if constexpr (BYTE == 2)
        asm("v_cvt_f32_ubyte2 %0, %1" : "=v"(r) : "v"(x));
    else
        asm("v_cvt_f32_ubyte3 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

// Per n-tile dequant constants of one K step.
struct DeqScale
{
    f32x2 mul;
    f32x2 add;
    uint32_t h2;
};

template <typename T>
__device__ __forceinline__ DeqScale make_scale(uint32_t sbits)
{
    DeqScale d;
    if constexpr (std::is_same_v<T, __hip_bfloat16>)
    {
        const float s = __builtin_bit_cast(float, sbits << 16);
        d.mul = f32x2{s, s * 0.0625f};
        d.add = f32x2{-8.f * s, -8.f * s};
        d.h2 = 0;
    }
    else
    {
        d.mul = f32x2{0.f, 0.f};
        d.add = f32x2{0.f, 0.f};
        d.h2 = sbits | (sbits << 16);
    }
    return d;
}

// 8 int4 (k0..k7, low nibble first) -> 8 values (q - 8) * scale packed as 4 x 2 x 16 bit.
// bf16: natural k order, fp32 math and truncation.
// fp16: packed half math, k order (0,4),(1,5),(2,6),(3,7); A is permuted to match in LDS.
template <typename T>
__device__ __forceinline__ i32x4 dequant8(uint32_t q, const DeqScale &d)
{
    i32x4 r;
    if constexpr (std::is_same_v<T, __hip_bfloat16>)
    {
        const uint32_t lo = q & 0x0f0f0f0fu; // k0, k2, k4, k6
        const uint32_t hi = q & 0xf0f0f0f0u; // 16 * (k1, k3, k5, k7)
        f32x2 p0 = {cvt_ubyte<0>(lo), cvt_ubyte<0>(hi)};
        f32x2 p1 = {cvt_ubyte<1>(lo), cvt_ubyte<1>(hi)};
        f32x2 p2 = {cvt_ubyte<2>(lo), cvt_ubyte<2>(hi)};
        f32x2 p3 = {cvt_ubyte<3>(lo), cvt_ubyte<3>(hi)};
        p0 = __builtin_elementwise_fma(p0, d.mul, d.add);
        p1 = __builtin_elementwise_fma(p1, d.mul, d.add);
        p2 = __builtin_elementwise_fma(p2, d.mul, d.add);
        p3 = __builtin_elementwise_fma(p3, d.mul, d.add);
        r[0] = (int)__builtin_amdgcn_perm(__builtin_bit_cast(u32x2, p0)[1], __builtin_bit_cast(u32x2, p0)[0], 0x07060302u);
        r[1] = (int)__builtin_amdgcn_perm(__builtin_bit_cast(u32x2, p1)[1], __builtin_bit_cast(u32x2, p1)[0], 0x07060302u);
        r[2] = (int)__builtin_amdgcn_perm(__builtin_bit_cast(u32x2, p2)[1], __builtin_bit_cast(u32x2, p2)[0], 0x07060302u);
        r[3] = (int)__builtin_amdgcn_perm(__builtin_bit_cast(u32x2, p3)[1], __builtin_bit_cast(u32x2, p3)[0], 0x07060302u);
    }
    else
    {
        using h2 = __attribute__((__vector_size__(2 * sizeof(_Float16)))) _Float16;
        const h2 s = __builtin_bit_cast(h2, d.h2);
        const uint32_t q1 = q >> 8;
        const uint32_t lo0 = (q & 0x000f000fu) | 0x64006400u;  // 1024 + k0, 1024 + k4
        const uint32_t hi0 = (q & 0x00f000f0u) | 0x64006400u;  // 1024 + 16 k1, ...
        const uint32_t lo1 = (q1 & 0x000f000fu) | 0x64006400u; // 1024 + k2, 1024 + k6
        const uint32_t hi1 = (q1 & 0x00f000f0u) | 0x64006400u;
        const h2 sub = {(_Float16)-1032.f, (_Float16)-1032.f};
        const h2 mul = {(_Float16)0.0625f, (_Float16)0.0625f};
        const h2 add = {(_Float16)-72.f, (_Float16)-72.f};
        r[0] = __builtin_bit_cast(int, (__builtin_bit_cast(h2, lo0) + sub) * s);
        r[1] = __builtin_bit_cast(int, __builtin_elementwise_fma(__builtin_bit_cast(h2, hi0), mul, add) * s);
        r[2] = __builtin_bit_cast(int, (__builtin_bit_cast(h2, lo1) + sub) * s);
        r[3] = __builtin_bit_cast(int, __builtin_elementwise_fma(__builtin_bit_cast(h2, hi1), mul, add) * s);
    }
    return r;
}

// 8 int4 (k0..k7, low nibble first) -> BIAS + q as 16-bit pairs (k0, k4), (k1, k5), (k2, k6), (k3, k7)
// Used for post-MMAC scaling (GS = 128).
template <typename T>
__device__ __forceinline__ i32x4 dequant8_raw(uint32_t q)
{
    constexpr uint32_t E = std::is_same_v<T, __hip_bfloat16> ? 0x43004300u : 0x64006400u;
    i32x4 r;
    r[0] = (int)((q & 0x000f000fu) | E);
    r[1] = (int)(((q >> 4) & 0x000f000fu) | E);
    r[2] = (int)(((q >> 8) & 0x000f000fu) | E);
    r[3] = (int)(((q >> 12) & 0x000f000fu) | E);
    return r;
}

// Packed -(BIAS + 8): bf16 -136 = 0xc308, fp16 -1032 = 0xe408 (both exact).
template <typename T>
constexpr uint32_t neg_bias2()
{
    return std::is_same_v<T, __hip_bfloat16> ? 0xc308c308u : 0xe408e408u;
}

template <typename T>
__device__ __forceinline__ float scale_f32(uint32_t bits)
{
    if constexpr (std::is_same_v<T, __hip_bfloat16>)
        return __builtin_bit_cast(float, bits << 16);
    else
        return (float)__builtin_bit_cast(_Float16, (uint16_t)bits);
}

// Permute 8 packed 16-bit elements (i32x4) from natural order (0,1),(2,3),(4,5),(6,7)
// into (0,4),(1,5),(2,6),(3,7) order to match fp16 dequant8 and dequant8_raw.
__device__ __forceinline__ i32x4 permute_a_pairs(i32x4 v)
{
    const uint32_t x0 = (uint32_t)v[0], x1 = (uint32_t)v[1];
    const uint32_t x2 = (uint32_t)v[2], x3 = (uint32_t)v[3];
    i32x4 out;
    out[0] = (int)__builtin_amdgcn_perm(x2, x0, 0x05040100u);
    out[1] = (int)__builtin_amdgcn_perm(x2, x0, 0x07060302u);
    out[2] = (int)__builtin_amdgcn_perm(x3, x1, 0x05040100u);
    out[3] = (int)__builtin_amdgcn_perm(x3, x1, 0x07060302u);
    return out;
}

// Two fp32 -> packed 16 bit, round to nearest even.
template <typename T>
__device__ __forceinline__ uint32_t pack2(float x, float y)
{
    if constexpr (std::is_same_v<T, __hip_bfloat16>)
    {
        uint32_t a = __builtin_bit_cast(uint32_t, x);
        uint32_t b = __builtin_bit_cast(uint32_t, y);
        a += 0x7fffu + ((a >> 16) & 1u);
        b += 0x7fffu + ((b >> 16) & 1u);
        return __builtin_amdgcn_perm(b, a, 0x07060302u);
    }
    else
    {
        using h2 = __attribute__((__vector_size__(2 * sizeof(_Float16)))) _Float16;
        h2 h = {(_Float16)x, (_Float16)y};
        return __builtin_bit_cast(uint32_t, h);
    }
}

// Two fp32 -> packed bf16, round half up in magnitude (ties away from zero).
__device__ __forceinline__ uint32_t pack2_bf16_rhu(float x, float y)
{
    const uint32_t a = __builtin_bit_cast(uint32_t, x) + 0x8000u;
    const uint32_t b = __builtin_bit_cast(uint32_t, y) + 0x8000u;
    return __builtin_amdgcn_perm(b, a, 0x07060302u);
}

template <typename T>
__device__ __forceinline__ float round16(float x)
{
    if constexpr (std::is_same_v<T, __hip_bfloat16>)
    {
        uint32_t a = __builtin_bit_cast(uint32_t, x);
        a += 0x7fffu + ((a >> 16) & 1u);
        return __builtin_bit_cast(float, a & 0xffff0000u);
    }
    else
    {
        return (float)(_Float16)x;
    }
}

template <typename T>
__device__ __forceinline__ float silu_mul(float gate, float up)
{
#ifdef MOE_W4A16_EXACT_SILU
    const float g = round16<T>(gate);
    float a = g * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-g * 1.44269504088896340736f));
    if constexpr (std::is_same_v<T, __hip_bfloat16>)
        a = round16<T>(a);
    return a * round16<T>(up);
#else
    return gate * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-gate * 1.44269504088896340736f)) * up;
#endif
}

template <typename T>
__device__ __forceinline__ f32x2 silu_mul2(f32x2 gate, f32x2 up)
{
#ifdef MOE_W4A16_EXACT_SILU
    return f32x2{silu_mul<T>(gate[0], up[0]), silu_mul<T>(gate[1], up[1])};
#else
    const f32x2 e = gate * f32x2{-1.44269504088896340736f, -1.44269504088896340736f};
    const f32x2 d = f32x2{__builtin_amdgcn_exp2f(e[0]), __builtin_amdgcn_exp2f(e[1])} + f32x2{1.0f, 1.0f};
    return gate * f32x2{__builtin_amdgcn_rcpf(d[0]), __builtin_amdgcn_rcpf(d[1])} * up;
#endif
}

constexpr int OPT_FRESH = 1;
constexpr int OPT_RHU = 2;
constexpr int OPT_SWZ = 4;

template <int OPT, int CHUNKS>
__device__ __forceinline__ int a_swz(int c)
{
    if constexpr ((OPT & OPT_SWZ) != 0 && CHUNKS == 16)
        return (c >> 1) & 7;
    else
        return c & 7;
}

// 4x4 butterfly transpose across lane groups lk = 0..3 (same lrow):
// maps (lk, lk+4, lk+8, lk+12) -> contiguous (4*lk, 4*lk+1, 4*lk+2, 4*lk+3).
// Must be called with all 64 lanes active (outside divergent token bounds checks).
__device__ __forceinline__ f32x4 transpose_4x4_f32(f32x4 v, int lrow, int lk)
{
    const int p1 = ((lk ^ 1) * 16 + lrow) * 4;
    const int p2 = ((lk ^ 2) * 16 + lrow) * 4;
    const bool odd = (lk & 1) != 0;
    const bool hi = (lk & 2) != 0;
    const int s1a = __builtin_bit_cast(int, odd ? v[0] : v[1]);
    const int s1b = __builtin_bit_cast(int, odd ? v[2] : v[3]);
    const float r1a = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(p1, s1a));
    const float r1b = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(p1, s1b));
    if (odd)
    {
        v[0] = r1a;
        v[2] = r1b;
    }
    else
    {
        v[1] = r1a;
        v[3] = r1b;
    }
    const int s2a = __builtin_bit_cast(int, hi ? v[0] : v[2]);
    const int s2b = __builtin_bit_cast(int, hi ? v[1] : v[3]);
    const float r2a = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(p2, s2a));
    const float r2b = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(p2, s2b));
    if (hi)
    {
        v[0] = r2a;
        v[1] = r2b;
    }
    else
    {
        v[2] = r2a;
        v[3] = r2b;
    }
    return v;
}

} // namespace w4a16_common
