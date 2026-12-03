// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include <torch/all.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>
#include <cmath>

#include "compat.h"
#include "dispatch_utils.h"
#include "silu_mul_kernels.h"

namespace moe_c {

constexpr float kFp8E4m3Max = 448.0f;
constexpr float kFp8ScaleEps = 1.0e-10f;

// Portable IEEE-754 float -> FP8 E4M3FN (1 sign, 4 exp bias=7, 3 mantissa, no Inf, max=448).
__device__ __forceinline__ uint8_t float_to_fp8_e4m3fn_sw(float val) {
  val = fminf(fmaxf(val, -kFp8E4m3Max), kFp8E4m3Max);
  uint32_t bits = __float_as_uint(val);
  uint32_t sign = (bits >> 24) & 0x80u;
  uint32_t abs_bits = bits & 0x7FFFFFFFu;
  if (abs_bits == 0u) return static_cast<uint8_t>(sign);

  int exp = static_cast<int>((abs_bits >> 23) & 0xFFu) - 127 + 7;
  uint32_t mant = abs_bits & 0x7FFFFFu;

  if (exp <= 0) {
    // Subnormal in E4M3: shift implicit 1 + mantissa
    if (exp < -3) return static_cast<uint8_t>(sign);
    uint32_t full_m = (0x800000u | mant);
    int shift = 21 - exp;
    uint32_t rounded = (full_m + (1u << (shift - 1)) - 1u + ((full_m >> shift) & 1u)) >> shift;
    return static_cast<uint8_t>(sign | (rounded & 0x7Fu));
  }
  if (exp > 15) {
    // Max finite E4M3FN is exp=15, mant=6 (0x7E = 448.0)
    return static_cast<uint8_t>(sign | 0x7Eu);
  }
  // Round-to-nearest-even to 3 mantissa bits
  uint32_t rne = (mant + 0x7FFFFu + ((mant >> 20) & 1u)) >> 20;
  if (rne == 8u) {
    rne = 0u;
    exp += 1;
  }
  if (exp > 15 || (exp == 15 && rne >= 7u)) {
    return static_cast<uint8_t>(sign | 0x7Eu);
  }
  return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp) << 3) | (rne & 0x7u));
}

// Pack 4 FP32 values -> uint32_t (4 x FP8 E4M3FN bytes).
// Uses native 4.44-cycle v_cvt_pk_fp8_f32 on gfx938.
__device__ __forceinline__ uint32_t pack_fp8x4_f32(float f0, float f1, float f2, float f3) {
  f0 = fminf(fmaxf(f0, -kFp8E4m3Max), kFp8E4m3Max);
  f1 = fminf(fmaxf(f1, -kFp8E4m3Max), kFp8E4m3Max);
  f2 = fminf(fmaxf(f2, -kFp8E4m3Max), kFp8E4m3Max);
  f3 = fminf(fmaxf(f3, -kFp8E4m3Max), kFp8E4m3Max);
#if defined(__gfx938__)
  int dst = __builtin_hcu_cvt_pk_fp8_f32(f0, f1, 0, false);
  dst = __builtin_hcu_cvt_pk_fp8_f32(f2, f3, dst, true);
  return static_cast<uint32_t>(dst);
#else
  uint32_t b0 = float_to_fp8_e4m3fn_sw(f0);
  uint32_t b1 = float_to_fp8_e4m3fn_sw(f1);
  uint32_t b2 = float_to_fp8_e4m3fn_sw(f2);
  uint32_t b3 = float_to_fp8_e4m3fn_sw(f3);
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
}

template <typename T>
__device__ __forceinline__ float to_float_fast(T v) {
  return static_cast<float>(v);
}
template <>
__device__ __forceinline__ float to_float_fast<__half>(__half v) {
  return __half2float(v);
}
template <>
__device__ __forceinline__ float to_float_fast<__hip_bfloat16>(__hip_bfloat16 v) {
  return __bfloat162float(v);
}

template <typename T>
__device__ __forceinline__ float silu_mul_for_quant(T gate, T up) {
  const float activated = glu_activation_elem<0, T>(
      to_float_fast(gate), to_float_fast(up), 0.0f, 0.0f);
  if constexpr (std::is_same_v<T, float>) {
    return activated;
  } else {
    // Preserve the intermediate rounding of the separate SiLU kernel.
    return to_float_fast(b32_to_b16<T>(activated));
  }
}

__device__ __forceinline__ float warp_reduce_max_64(float val) {
#pragma unroll
  for (int offset = 32; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_xor(val, offset, 64));
  }
  return val;
}

__device__ __forceinline__ float warp_reduce_max_32(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_xor(val, offset, 32));
  }
  return val;
}

template <typename T, int N>
struct alignas(sizeof(T) * N) SiluVec {
  T val[N];
};

// Fast single-pass register-resident 32-lane sub-warp kernel (2 rows per 64-lane warp).
// Handles any inter_dim <= 256 with inter_dim % 8 == 0 at 2x lane utilization.
template <typename scalar_t, int WARPS_PER_BLOCK>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 64)
silu_and_mul_quant_fp8_subwarp32_kernel(
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    const scalar_t* __restrict__ input,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_mask,
    int64_t num_rows,
    int inter_dim,
    int num_experts) {
  using native_t = typename std::conditional_t<
      std::is_same_v<scalar_t, c10::Half>, __half,
      typename std::conditional_t<
          std::is_same_v<scalar_t, c10::BFloat16>, __hip_bfloat16,
          scalar_t>>;
  using InVec8 = SiluVec<native_t, 8>;

  const int warp_id = static_cast<int>(threadIdx.x) >> 6;
  const int lane_id = static_cast<int>(threadIdx.x) & 63;
  const int sub_warp = lane_id >> 5;
  const int sub_lane = lane_id & 31;
  const int64_t row =
      (static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_id) * 2 + sub_warp;
  if (row >= num_rows) return;

  if (expert_mask != nullptr && topk_ids != nullptr) {
    const int e = topk_ids[row];
    if (e < 0 || e >= num_experts || expert_mask[e] == 0) return;
  }

  const int n_vec8 = inter_dim >> 3;
  const InVec8* gate_row =
      reinterpret_cast<const InVec8*>(input + row * (static_cast<int64_t>(inter_dim) * 2));
  const InVec8* up_row = gate_row + n_vec8;
  uint2* out_row = reinterpret_cast<uint2*>(out_fp8 + row * inter_dim);

  float y_reg[8];
  float max_abs = 0.0f;

  if (sub_lane < n_vec8) {
    const InVec8 g = gate_row[sub_lane];
    const InVec8 u = up_row[sub_lane];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float y = silu_mul_for_quant(g.val[i], u.val[i]);
      y_reg[i] = y;
      max_abs = fmaxf(max_abs, fabsf(y));
    }
  }

  max_abs = warp_reduce_max_32(max_abs);
  const float safe_max = fmaxf(max_abs, kFp8ScaleEps);
  const float scale = safe_max / kFp8E4m3Max;
  const float inv_scale = kFp8E4m3Max / safe_max;
  if (sub_lane == 0) {
    out_scale[row] = scale;
  }

  if (sub_lane < n_vec8) {
    uint2 packed;
    packed.x = pack_fp8x4_f32(
        y_reg[0] * inv_scale, y_reg[1] * inv_scale,
        y_reg[2] * inv_scale, y_reg[3] * inv_scale);
    packed.y = pack_fp8x4_f32(
        y_reg[4] * inv_scale, y_reg[5] * inv_scale,
        y_reg[6] * inv_scale, y_reg[7] * inv_scale);
    out_row[sub_lane] = packed;
  }
}

// Fast single-pass register-resident warp-per-row kernel.
// Handles any inter_dim <= MAX_CHUNKS * 512 with inter_dim % 8 == 0.
// Zero LDS, zero __syncthreads(), 128-bit coalesced BF16/FP16 loads, 64-bit FP8 stores.
template <typename scalar_t, int MAX_CHUNKS, int WARPS_PER_BLOCK>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 64)
silu_and_mul_quant_fp8_warp_kernel(
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    const scalar_t* __restrict__ input,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_mask,
    int64_t num_rows,
    int inter_dim,
    int num_experts) {
  using native_t = typename std::conditional_t<
      std::is_same_v<scalar_t, c10::Half>, __half,
      typename std::conditional_t<
          std::is_same_v<scalar_t, c10::BFloat16>, __hip_bfloat16,
          scalar_t>>;
  using InVec8 = SiluVec<native_t, 8>;

  const int warp_id = static_cast<int>(threadIdx.x) >> 6;
  const int lane_id = static_cast<int>(threadIdx.x) & 63;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_id;
  if (row >= num_rows) return;

  if (expert_mask != nullptr && topk_ids != nullptr) {
    const int e = topk_ids[row];
    if (e < 0 || e >= num_experts || expert_mask[e] == 0) return;
  }

  const int n_vec8 = inter_dim >> 3;  // inter_dim / 8
  const InVec8* gate_row =
      reinterpret_cast<const InVec8*>(input + row * (static_cast<int64_t>(inter_dim) * 2));
  const InVec8* up_row = gate_row + n_vec8;
  uint2* out_row = reinterpret_cast<uint2*>(out_fp8 + row * inter_dim);

  float y_reg[MAX_CHUNKS][8];
  float max_abs = 0.0f;

#pragma unroll
  for (int c = 0; c < MAX_CHUNKS; ++c) {
    const int vidx = c * 64 + lane_id;
    if (vidx < n_vec8) {
      const InVec8 g = gate_row[vidx];
      const InVec8 u = up_row[vidx];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float y = silu_mul_for_quant(g.val[i], u.val[i]);
        y_reg[c][i] = y;
        max_abs = fmaxf(max_abs, fabsf(y));
      }
    }
  }

  max_abs = warp_reduce_max_64(max_abs);
  const float safe_max = fmaxf(max_abs, kFp8ScaleEps);
  const float scale = safe_max / kFp8E4m3Max;
  const float inv_scale = kFp8E4m3Max / safe_max;
  if (lane_id == 0) {
    out_scale[row] = scale;
  }

#pragma unroll
  for (int c = 0; c < MAX_CHUNKS; ++c) {
    const int vidx = c * 64 + lane_id;
    if (vidx < n_vec8) {
      uint2 packed;
      packed.x = pack_fp8x4_f32(
          y_reg[c][0] * inv_scale, y_reg[c][1] * inv_scale,
          y_reg[c][2] * inv_scale, y_reg[c][3] * inv_scale);
      packed.y = pack_fp8x4_f32(
          y_reg[c][4] * inv_scale, y_reg[c][5] * inv_scale,
          y_reg[c][6] * inv_scale, y_reg[c][7] * inv_scale);
      out_row[vidx] = packed;
    }
  }
}

// General two-pass block-per-row fallback for arbitrary inter_dim (any alignment / size).
template <typename scalar_t>
__global__ void __launch_bounds__(256)
silu_and_mul_quant_fp8_general_kernel(
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    const scalar_t* __restrict__ input,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_mask,
    int64_t num_rows,
    int inter_dim,
    int num_experts) {
  using native_t = typename std::conditional_t<
      std::is_same_v<scalar_t, c10::Half>, __half,
      typename std::conditional_t<
          std::is_same_v<scalar_t, c10::BFloat16>, __hip_bfloat16,
          scalar_t>>;

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= num_rows) return;

  if (expert_mask != nullptr && topk_ids != nullptr) {
    const int e = topk_ids[row];
    if (e < 0 || e >= num_experts || expert_mask[e] == 0) return;
  }

  const native_t* gate_row =
      reinterpret_cast<const native_t*>(input + row * (static_cast<int64_t>(inter_dim) * 2));
  const native_t* up_row = gate_row + inter_dim;
  uint8_t* out_row = out_fp8 + row * inter_dim;

  float max_abs = 0.0f;
  for (int col = static_cast<int>(threadIdx.x); col < inter_dim; col += 256) {
    const float y = silu_mul_for_quant(gate_row[col], up_row[col]);
    max_abs = fmaxf(max_abs, fabsf(y));
  }

  __shared__ float warp_max[4];
  max_abs = warp_reduce_max_64(max_abs);
  const int warp_id = static_cast<int>(threadIdx.x) >> 6;
  const int lane_id = static_cast<int>(threadIdx.x) & 63;
  if (lane_id == 0) warp_max[warp_id] = max_abs;
  __syncthreads();

  float row_max = fmaxf(fmaxf(warp_max[0], warp_max[1]), fmaxf(warp_max[2], warp_max[3]));
  const float safe_max = fmaxf(row_max, kFp8ScaleEps);
  const float scale = safe_max / kFp8E4m3Max;
  const float inv_scale = kFp8E4m3Max / safe_max;
  if (threadIdx.x == 0) {
    out_scale[row] = scale;
  }

  for (int col = static_cast<int>(threadIdx.x); col < inter_dim; col += 256) {
    const float y = silu_mul_for_quant(gate_row[col], up_row[col]);
    out_row[col] = float_to_fp8_e4m3fn_sw(y * inv_scale);
  }
}

inline void silu_and_mul_quant_fp8(
    torch::Tensor& out_fp8,
    torch::Tensor& out_scale,
    torch::Tensor& input,
    c10::optional<torch::Tensor> topk_ids = c10::nullopt,
    c10::optional<torch::Tensor> expert_mask = c10::nullopt,
    int64_t num_experts = 0) {
  TORCH_CHECK(input.is_cuda() && out_fp8.is_cuda() && out_scale.is_cuda(),
              "silu_and_mul_quant_fp8: tensors must be on GPU");
  TORCH_CHECK(input.is_contiguous() && out_fp8.is_contiguous() && out_scale.is_contiguous(),
              "silu_and_mul_quant_fp8: tensors must be contiguous");
  TORCH_CHECK(out_fp8.element_size() == 1,
              "silu_and_mul_quant_fp8: out_fp8 must be 1-byte FP8/uint8 tensor");
  TORCH_CHECK(out_scale.scalar_type() == at::ScalarType::Float,
              "silu_and_mul_quant_fp8: out_scale must be float32");
  const int64_t cols2 = input.size(-1);
  TORCH_CHECK(cols2 > 0 && (cols2 % 2) == 0,
              "silu_and_mul_quant_fp8: input last dim must be positive and even");
  const int inter_dim = static_cast<int>(cols2 / 2);
  const int64_t num_rows = input.numel() / cols2;
  if (num_rows == 0) return;

  TORCH_CHECK(out_fp8.numel() == num_rows * inter_dim,
              "silu_and_mul_quant_fp8: out_fp8 numel mismatch");
  TORCH_CHECK(out_scale.numel() == num_rows,
              "silu_and_mul_quant_fp8: out_scale numel mismatch");

  const int32_t* topk_ids_ptr =
      (topk_ids.has_value() && topk_ids->defined()) ? topk_ids->data_ptr<int32_t>() : nullptr;
  const int32_t* expert_mask_ptr =
      (expert_mask.has_value() && expert_mask->defined()) ? expert_mask->data_ptr<int32_t>() : nullptr;

  const auto device_guard = at::hip::OptionalHIPGuardMasqueradingAsCUDA(device_of(input));
  const hipStream_t stream = at::hip::getCurrentHIPStream();
  uint8_t* out_ptr = reinterpret_cast<uint8_t*>(out_fp8.data_ptr());
  float* scale_ptr = out_scale.data_ptr<float>();

  const bool fast_vec = ((inter_dim % 8) == 0) && (inter_dim <= 2048) &&
                        (input.scalar_type() == at::ScalarType::BFloat16 ||
                         input.scalar_type() == at::ScalarType::Half);

  MOE_DISPATCH_FLOATING_TYPES(input.scalar_type(), "silu_and_mul_quant_fp8", [&] {
    if (fast_vec && inter_dim <= 256) {
      if (num_rows <= 1024) {
        constexpr int W = 1;
        dim3 grid(static_cast<unsigned int>((num_rows + W * 2 - 1) / (W * 2)));
        dim3 block(W * 64);
        silu_and_mul_quant_fp8_subwarp32_kernel<scalar_t, W><<<grid, block, 0, stream>>>(
            out_ptr, scale_ptr, input.data_ptr<scalar_t>(),
            topk_ids_ptr, expert_mask_ptr, num_rows, inter_dim, static_cast<int>(num_experts));
      } else {
        constexpr int W = 4;
        dim3 grid(static_cast<unsigned int>((num_rows + W * 2 - 1) / (W * 2)));
        dim3 block(W * 64);
        silu_and_mul_quant_fp8_subwarp32_kernel<scalar_t, W><<<grid, block, 0, stream>>>(
            out_ptr, scale_ptr, input.data_ptr<scalar_t>(),
            topk_ids_ptr, expert_mask_ptr, num_rows, inter_dim, static_cast<int>(num_experts));
      }
    } else if (fast_vec) {
      if (num_rows <= 512) {
        // Small Decode M: 1 warp/block keeps all 72 CUs active!
        constexpr int W = 1;
        dim3 grid(static_cast<unsigned int>((num_rows + W - 1) / W));
        dim3 block(W * 64);
        if (inter_dim <= 512) {
          silu_and_mul_quant_fp8_warp_kernel<scalar_t, 1, W><<<grid, block, 0, stream>>>(
              out_ptr, scale_ptr, input.data_ptr<scalar_t>(),
              topk_ids_ptr, expert_mask_ptr, num_rows, inter_dim, static_cast<int>(num_experts));
        } else if (inter_dim <= 1024) {
          silu_and_mul_quant_fp8_warp_kernel<scalar_t, 2, W><<<grid, block, 0, stream>>>(
              out_ptr, scale_ptr, input.data_ptr<scalar_t>(),
              topk_ids_ptr, expert_mask_ptr, num_rows, inter_dim, static_cast<int>(num_experts));
        } else {
          silu_and_mul_quant_fp8_warp_kernel<scalar_t, 4, W><<<grid, block, 0, stream>>>(
              out_ptr, scale_ptr, input.data_ptr<scalar_t>(),
              topk_ids_ptr, expert_mask_ptr, num_rows, inter_dim, static_cast<int>(num_experts));
        }
      } else {
        // Prefill: 4 warps/block for high wave occupancy and low block-launch overhead.
        constexpr int W = 4;
        dim3 grid(static_cast<unsigned int>((num_rows + W - 1) / W));
        dim3 block(W * 64);
        if (inter_dim <= 512) {
          silu_and_mul_quant_fp8_warp_kernel<scalar_t, 1, W><<<grid, block, 0, stream>>>(
              out_ptr, scale_ptr, input.data_ptr<scalar_t>(),
              topk_ids_ptr, expert_mask_ptr, num_rows, inter_dim, static_cast<int>(num_experts));
        } else if (inter_dim <= 1024) {
          silu_and_mul_quant_fp8_warp_kernel<scalar_t, 2, W><<<grid, block, 0, stream>>>(
              out_ptr, scale_ptr, input.data_ptr<scalar_t>(),
              topk_ids_ptr, expert_mask_ptr, num_rows, inter_dim, static_cast<int>(num_experts));
        } else {
          silu_and_mul_quant_fp8_warp_kernel<scalar_t, 4, W><<<grid, block, 0, stream>>>(
              out_ptr, scale_ptr, input.data_ptr<scalar_t>(),
              topk_ids_ptr, expert_mask_ptr, num_rows, inter_dim, static_cast<int>(num_experts));
        }
      }
    } else {
      dim3 grid(static_cast<unsigned int>(num_rows));
      dim3 block(256);
      silu_and_mul_quant_fp8_general_kernel<scalar_t><<<grid, block, 0, stream>>>(
          out_ptr, scale_ptr, input.data_ptr<scalar_t>(),
          topk_ids_ptr, expert_mask_ptr, num_rows, inter_dim, static_cast<int>(num_experts));
    }
  });
}

}  // namespace moe_c
