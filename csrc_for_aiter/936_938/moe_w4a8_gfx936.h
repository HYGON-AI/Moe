// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once
#include "moe_w4a8_opt.h"

namespace moe_w4a8_gfx936 {
using I4 = int __attribute__((ext_vector_type(4)));
using U4 = unsigned __attribute__((ext_vector_type(4)));
using U2 = unsigned __attribute__((ext_vector_type(2)));
using F2 = float __attribute__((ext_vector_type(2)));
using H = __hip_bfloat16;

__device__ __forceinline__ U2 unpack(unsigned p) {
  return U2{p & 0xf0f0f0f0u, (p << 4) & 0xf0f0f0f0u};
}
__device__ __forceinline__ I4 mma(U2 b, U2 a, I4 c) {
  using I8 = signed char __attribute__((ext_vector_type(8)));
  return __builtin_hcu_mmac_i32_16x16x32_i8(__builtin_bit_cast(I8, b), __builtin_bit_cast(I8, a),
                                            c);
}

// The four waves share one 512-byte row per route in LDS. Each wave
// produces 128 columns and consumes Marlin INT4 weights without repacking.
template <int WM>
__global__ void __launch_bounds__(256)
    down(const U4* __restrict__ x, const U4* __restrict__ w, H* __restrict__ y,
         const float* __restrict__ sx, const float* __restrict__ sw, const float* __restrict__ prob,
         const int* __restrict__ ids, const int* __restrict__ experts,
         const int* __restrict__ count, int rows) {
  constexpr int WN = 128, M = WM / 16, N = WN / 32;
  const int bm = blockIdx.x / 4;
  if (bm * WM >= *count) return;
  const int bn = (blockIdx.x % 4) * 4 + threadIdx.x / 64;
  const int e = experts[bm];
  if (e < 0) {
    // A masked expert contributes zero to the weighted sum.
    for (int i = threadIdx.x; i < WM * 512; i += 256) {
      int id = ids[bm * WM + i / 512];
      if (static_cast<unsigned>(id) < static_cast<unsigned>(rows))
        y[id * 2048 + (blockIdx.x % 4) * 512 + i % 512] = __float2bfloat16(0.0f);
    }
    return;
  }
  const int l = threadIdx.x % 64, r = l % 16, t = l / 16;
  __shared__ U4 tile[WM * 32];
#pragma unroll
  for (int q = 0; q < WM / 8; q++) {
    const int row = q * 8 + threadIdx.x / 32;
    const int col = threadIdx.x % 32;
    const int id = min(ids[bm * WM + row], rows - 1);
    tile[row * 32 + col] = x[id * 32 + col];
  }
  __syncthreads();
  int dst[M][4];
  float mul[M][4];
  F2 ws[N];
#pragma unroll
  for (int m = 0; m < M; m++) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      int id = ids[bm * WM + m * 16 + i * 4 + t];
      int safe = min(id, rows - 1);
      dst[m][i] = id;
      mul[m][i] = prob[safe] * sx[safe];
    }
  }
#pragma unroll
  for (int n = 0; n < N; n++)
    ws[n] = reinterpret_cast<const F2*>(sw)[e * 1024 + bn * (WN / 2) + n * 16 + r];

  I4 acc[M][N][2] = {};
  // With the DTK 26.10 AITER VGPR flags a partial unroll stalls the
  // four waves on the long K loop. Expose all eight independent K tiles.
#pragma unroll 8
  for (int k = 0; k < 8; k++) {
    U4 a[M], b[N];
#pragma unroll
    for (int m = 0; m < M; m++) a[m] = tile[(m * 16 + r) * 32 + k * 4 + t];
#pragma unroll
    for (int n = 0; n < N; n++) b[n] = w[e * 32768 + k * 4096 + (bn * N + n) * 64 + l];
#pragma unroll
    for (int n = 0; n < N; n++) {
#pragma unroll
      for (int j = 0; j < 2; j++) {
        U2 b0 = unpack(b[n][2 * j]), b1 = unpack(b[n][2 * j + 1]);
#pragma unroll
        for (int m = 0; m < M; m++) {
          acc[m][n][j] = mma(b0, a[m].xy, acc[m][n][j]);
          acc[m][n][j] = mma(b1, a[m].zw, acc[m][n][j]);
        }
      }
    }
  }
  // |acc| <= 512*128*128. Checking scales once per lane rules out
  // overflow to infinity followed by multiplication by zero.
  unsigned hi = 0;
#pragma unroll
  for (int m = 0; m < M; m++)
#pragma unroll
    for (int i = 0; i < 4; i++) hi = max(hi, __float_as_uint(mul[m][i]) & 0x7fffffffu);
#pragma unroll
  for (int n = 0; n < N; n++)
#pragma unroll
    for (int j = 0; j < 2; j++) hi = max(hi, __float_as_uint(ws[n][j]) & 0x7fffffffu);

  auto store = [&](auto check_special) {
#pragma unroll
    for (int m = 0; m < M; m++) {
#pragma unroll
      for (int i = 0; i < 4; i++) {
        int id = dst[m][i];
        if (id < rows) {
#pragma unroll
          for (int n = 0; n < N; n++) {
            unsigned bits[2];
#pragma unroll
            for (int j = 0; j < 2; j++) {
              float f = float(acc[m][n][j][i]) * mul[m][i] * ws[n][j];
              unsigned u = __float_as_uint(f);
              unsigned z = u + 0x7fff + ((u >> 16) & 1);
              if constexpr (decltype(check_special)::value) {
                unsigned special = u | ((u & 0xffff) ? 0x10000u : 0u);
                z = (u & 0x7f800000) == 0x7f800000 ? special : z;
              }
              bits[j] = z;
            }
            const unsigned pair = __builtin_amdgcn_perm(bits[1], bits[0], 0x07060302);
            reinterpret_cast<unsigned*>(y)[id * 1024 + bn * (WN / 2) + n * 16 + r] = pair;
          }
        }
      }
    }
  };
  if (__builtin_expect(hi < (127u + 100u) << 23, 1))
    store(std::false_type{});
  else
    store(std::true_type{});
}

// The caller validates architecture, layout and alignment. The alignment
// buffer capacity can exceed the actual number of padded routes.
template <int BM>
inline void launch(const GemmParams_w4a8<char, bhalf_t>& p, hipStream_t stream) {
  static_assert(BM == 32 || BM == 64);
  const unsigned blocks = p.sorted_token_lens / BM;
  if (p.topk_weights == nullptr) {
    MOE_W4A8_I8_PERCHANNEL_MARLIN_HIP_NT_PREFILL_UP_GEMM1N256<bhalf_t, char, 4, BM, 128, 64, BM, 32,
                                                              64, 1, 1, 2, 4, true, true>
        <<<dim3(1, 2, blocks), 256, BM * 128, stream>>>(
            p.ptr_A, p.ptr_B0, p.ptr_C, p.ptr_A_scale, p.ptr_B_scale, nullptr, p.sorted_token_ids,
            p.expert_ids, p.num_tokens_post_pad_ptr, p.size_m, 1024, 2048, 1, 1, 1024, 1, 1,
            p.sorted_token_lens, 8, 8);
  } else {
    down<BM><<<blocks * 4, 256, 0, stream>>>(
        reinterpret_cast<const U4*>(p.ptr_A), reinterpret_cast<const U4*>(p.ptr_B0), p.ptr_C,
        p.ptr_A_scale, p.ptr_B_scale, p.topk_weights, p.sorted_token_ids, p.expert_ids,
        p.num_tokens_post_pad_ptr, p.size_m);
  }
}
}  // namespace moe_w4a8_gfx936
