// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once
#include "moe_w16a16_utils.h"
#include "moe_w16a16_config.h"
namespace at
{
  namespace native
  {

#define BOOL_SWITCH(COND, CONST_NAME, ...) \
  [&] {                                         \
    if (COND) {                                 \
      constexpr static bool CONST_NAME = true;  \
      return __VA_ARGS__();                     \
    } else {                                    \
      constexpr static bool CONST_NAME = false; \
      return __VA_ARGS__();                     \
    } }()

#define ATOMIC_SWITCH(COND, CONST_NAME, ...) \
  [&] {                                         \
    if (COND) {                                 \
      torch::Tensor output_tmp = output.alias();\
      constexpr static bool CONST_NAME = true;  \
      const int BLOCK_SIZE_K_ = 128;            \
      return __VA_ARGS__();                     \
    } else {                                    \
      torch::Tensor output_tmp = output.alias();\
      constexpr static bool CONST_NAME = false; \
      const int BLOCK_SIZE_K_ = 128;            \
      return __VA_ARGS__();                     \
    } }()

    /****************************************kernel*************************************************/

    template <
        typename Element,
        uint16_t WARP_NUM,
        uint16_t BLOCK_SIZE_M,
        uint16_t BLOCK_SIZE_N,
        uint16_t BLOCK_SIZE_K,
        uint16_t WARP_M,
        uint16_t WARP_N,
        uint16_t WARP_K,
        bool mul_topk_weight,
        bool USE_BPERMUTE = false>
    __attribute__((hcu_co_issue_vgpr_size(256)))
    __global__ void __launch_bounds__(WARP_NUM * 64) MOE_W16A16_MARLIN_HIP_NN_DECODE_UP(
        const Element *__restrict__ input,
        const Element *__restrict__ qweight,
        Element *__restrict__ output,
        const float *__restrict__ topk_weights,
        const int32_t *__restrict__ sorted_token_ids,
        const int32_t *__restrict__ expert_ids,
        const int32_t *__restrict__ num_tokens_post_pad,
        uint32_t size_m,
        uint32_t size_n,
        uint32_t size_k,
        uint32_t size_kb,
        uint32_t sorted_token_lens,
        uint32_t top_k,
        uint32_t delta,
        uint32_t expert_num)
    {
      const int bidx = blockIdx.z; // 分别在三个方向上都有block pid_m m方向分块,可以理解为按照专家或者专家对应的token来并行
      const int bidy = blockIdx.y; // pid_n
      const int bidz = blockIdx.x; // pid_k

      if (bidx * BLOCK_SIZE_M >= num_tokens_post_pad[0])
        return; // 对于无效的block,直接返回
      if (!w16a16_ck_valid_up(sorted_token_ids[bidx * BLOCK_SIZE_M], size_m, top_k))
        return; // 对于无效的block,直接返回
      constexpr int STAGES = 2;
      const uint32_t delta_bidx = bidx / delta;
      const int32_t expert_id = expert_ids[delta_bidx]; // 专家的索引
      if (expert_id >= expert_num || expert_id < 0)
        return;

      const uint64_t expert_offset = ((uint64_t)size_n) * size_kb * expert_id; // 这个是对应专家的weight偏移

      const uint64_t qweight_offset = expert_offset + bidy * BLOCK_SIZE_N * 16; // 具体偏移到对应专家的weight的某一个小的分块

      const uint32_t output_offset = bidy * BLOCK_SIZE_N;

      auto g_qweight = qweight + qweight_offset;
      auto g_input = input;
      Element *g_output;
      g_output = output + output_offset;
      constexpr int mfma_m = 16;
      constexpr int mfma_n = 16;
      constexpr int mfma_k = 16;

      int warp_id_vec = threadIdx.x / 64; // warp id in a block
      int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec);
      int lane_id = threadIdx.x & 63; // thread_id
      int row_id = lane_id % 16;
      int col_id = lane_id / 16;

      const int warp_n_num = BLOCK_SIZE_N / (WARP_N * 2);
      const int warp_k_num = BLOCK_SIZE_K / WARP_K;

      int warp_k_id = warp_id % warp_k_num;
      int warp_n_id = warp_id / warp_k_num;

      if (bidy * BLOCK_SIZE_N * 16 + warp_n_id * (WARP_N / mfma_n) * 64 * 8 >= size_n)
        return;
      extern __shared__ uint8_t smem3[]; // 声明lds信息
      float *output_lds = (float *)&(smem3);

      const int *sorted_token_ids_offset = sorted_token_ids;
      f16_vec<WARP_K / 4, Element> A_reg[WARP_M / mfma_m][2];
      f16_vec<WARP_K / 2, Element> B_reg[WARP_N / mfma_n][2];

      floatx4 C_reg[1][2 * (WARP_M / 16) * (WARP_N / 16)];
      for (int init = 0; init < (2 * (WARP_M / 16) * (WARP_N / 16)); init++)
      {
        C_reg[0][init] = {0.0, 0.0, 0.0, 0.0};
      }
      if (WARP_K == 32)
      {
        MOE_W16A16_MARLIN_HIP_NN_DECODE_UP_kpack2_kernel<false, WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, WARP_M, WARP_N, WARP_K, STAGES, Element>(g_input, g_qweight, size_m, A_reg, B_reg, C_reg, warp_id, size_k, size_n, top_k, sorted_token_ids_offset, sorted_token_lens, expert_id, bidx, bidy);
      }
      else
      {
        MOE_W16A16_MARLIN_HIP_NN_DECODE_UP_kernel<false, WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, WARP_M, WARP_N, WARP_K, STAGES, Element>(g_input, g_qweight, size_m, A_reg, B_reg, C_reg, warp_id, size_k, size_n, top_k, sorted_token_ids_offset, sorted_token_lens, expert_id, bidx, bidy);
      }
      if (warp_k_id == 0)
      {
        const int real_n = size_n >> 4;
        if constexpr (USE_BPERMUTE)
        {
          using vec_u32_4 = __attribute__((__vector_size__(4 * sizeof(uint32_t)))) uint32_t;
#pragma unroll
          for (int m_tile = 0; m_tile < WARP_M / mfma_m; m_tile++)
          {
            const int sorted_token_id = sorted_token_ids_offset[std::min(bidx * BLOCK_SIZE_M + m_tile * mfma_m + row_id, int(sorted_token_lens - 1))];
            const int token_index = w16a16_ck_flat_id(sorted_token_id, top_k);
            const bool valid = w16a16_ck_valid_up(sorted_token_id, size_m, top_k);
            Element *row_ptr = g_output + static_cast<uint64_t>(token_index) * real_n + warp_n_id * WARP_N * 2;
#pragma unroll
            for (int n_tile = 0; n_tile < WARP_N / mfma_n; n_tile++)
            {
              vec_u32_4 out_vec;
#pragma unroll
              for (int r = 0; r < 4; r++)
              {
                const float v0 = (C_reg[0][(m_tile * (WARP_N / mfma_n) + n_tile) * 2 + 0])[r];
                const float v1 = (C_reg[0][(m_tile * (WARP_N / mfma_n) + n_tile) * 2 + 1])[r];
                const uint32_t packed =
                    (static_cast<uint32_t>(w16_f32_to_f16<Element>(v1)) << 16) |
                    static_cast<uint32_t>(w16_f32_to_f16<Element>(v0));
                const uint32_t g0 = __builtin_amdgcn_ds_bpermute((row_id + 0) << 2, packed);
                const uint32_t g1 = __builtin_amdgcn_ds_bpermute((row_id + 16) << 2, packed);
                const uint32_t g2 = __builtin_amdgcn_ds_bpermute((row_id + 32) << 2, packed);
                const uint32_t g3 = __builtin_amdgcn_ds_bpermute((row_id + 48) << 2, packed);
                if (col_id == r)
                {
                  out_vec[0] = g0;
                  out_vec[1] = g1;
                  out_vec[2] = g2;
                  out_vec[3] = g3;
                }
              }
              const int col_off = n_tile * 32 + col_id * 8;
              if (valid && (bidy * BLOCK_SIZE_N + warp_n_id * WARP_N * 2 + col_off < real_n))
              {
                *reinterpret_cast<vec_u32_4 *>(row_ptr + col_off) = out_vec;
              }
            }
          }
        }
        else
        {
          using vec_bf16_2 = __attribute__((__vector_size__(2 * sizeof(uint16_t)))) uint16_t;
          for (int m_tile = 0; m_tile < WARP_M / mfma_m; m_tile++)
          {
            int sorted_token_id = sorted_token_ids_offset[std::min(bidx * BLOCK_SIZE_M + m_tile * mfma_m + row_id, int(sorted_token_lens - 1))];
            int token_index = w16a16_ck_flat_id(sorted_token_id, top_k);
            if (w16a16_ck_valid_up(sorted_token_id, size_m, top_k))
            {
#pragma unroll
              for (int n_tile = 0; n_tile < WARP_N / mfma_n; n_tile++)
              {
                for (int i = 0; i < 4; i++)
                {
                  vec_bf16_2 D;
                  for (int j = 0; j < 2; j++)
                  {
                    (reinterpret_cast<uint16_t *>(&D))[j] = w16_f32_to_f16<Element>((C_reg[0][(m_tile * (WARP_N / mfma_n) + n_tile) * 2 + j])[i]);
                  }
                  *reinterpret_cast<vec_bf16_2 *>(&g_output[static_cast<uint64_t>(token_index) * real_n + warp_n_id * WARP_N * 2 + n_tile * 32 + col_id * 2 + i * 8]) = D;
                }
              }
            }
          }
        }
      }
    }

    template <
        typename Element,
        uint16_t WARP_NUM,
        uint16_t BLOCK_SIZE_M,
        uint16_t BLOCK_SIZE_N,
        uint16_t BLOCK_SIZE_K,
        uint16_t WARP_M,
        uint16_t WARP_N,
        uint16_t WARP_K,
        bool mul_topk_weight,
        bool USE_BPERMUTE = false>
    __attribute__((hcu_co_issue_vgpr_size(256)))
    __global__ void __launch_bounds__(WARP_NUM * 64) MOE_W16A16_MARLIN_HIP_NN_DECODE_DOWN(
        const Element *__restrict__ input,
        const Element *__restrict__ qweight,
        Element *__restrict__ output,
        const float *__restrict__ topk_weights,
        const int32_t *__restrict__ sorted_token_ids,
        const int32_t *__restrict__ expert_ids,
        const int32_t *__restrict__ num_tokens_post_pad,
        uint32_t size_m,
        uint32_t size_n,
        uint32_t size_k,
        uint32_t size_kb,
        uint32_t sorted_token_lens,
        uint32_t top_k,
        uint32_t delta,
        uint32_t expert_num)
    {
      const int bidx = blockIdx.z; // 分别在三个方向上都有block pid_m m方向分块,可以理解为按照专家或者专家对应的token来并行
      const int bidy = blockIdx.y; // pid_n
      const int bidz = blockIdx.x; // pid_k

      if (bidx * BLOCK_SIZE_M >= num_tokens_post_pad[0])
        return; // 对于无效的block,直接返回
      if (!w16a16_ck_valid_down(sorted_token_ids[bidx * BLOCK_SIZE_M], size_m, top_k))
        return; // 对于无效的block,直接返回
      constexpr int STAGES = 2;
      const uint32_t delta_bidx = bidx / delta;
      const int32_t expert_id = expert_ids[delta_bidx]; // 专家的索引
      if (expert_id >= expert_num || expert_id < 0)
        return;

      const uint64_t expert_offset = ((uint64_t)size_n) * size_kb * expert_id; // 这个是对应专家的weight偏移

      const uint64_t qweight_offset = expert_offset + bidy * BLOCK_SIZE_N * 16; // 具体偏移到对应专家的weight的某一个小的分块

      const uint32_t output_offset = bidy * BLOCK_SIZE_N;

      auto g_qweight = qweight + qweight_offset;
      auto g_input = input;
      Element *g_output;
      g_output = output + output_offset;
      constexpr int mfma_m = 16;
      constexpr int mfma_n = 16;
      constexpr int mfma_k = 16;

      int warp_id_vec = threadIdx.x / 64;                        // warp id in a block
      int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec); // 用于对warp id直接进行广播，不同一个block中的每个线程都去计算threadIdx.x / 64
      int lane_id = threadIdx.x & 63;                            // thread_id
      int row_id = lane_id % 16;
      int col_id = lane_id / 16;

      const int warp_n_num = BLOCK_SIZE_N / (WARP_N * 2);
      const int warp_k_num = BLOCK_SIZE_K / WARP_K;

      int warp_k_id = warp_id % warp_k_num;
      int warp_n_id = warp_id / warp_k_num;
      if (bidy * BLOCK_SIZE_N * 16 + warp_n_id * (WARP_N / mfma_n) * 64 * 8 >= size_n)
        return;
      extern __shared__ uint8_t smem3[]; // 声明lds信息
      float *output_lds = (float *)&(smem3);

      const int *sorted_token_ids_offset = sorted_token_ids;
      f16_vec<WARP_K / 4, Element> A_reg[WARP_M / mfma_m][2];
      f16_vec<WARP_K / 2, Element> B_reg[WARP_N / mfma_n][2];

      floatx4 C_reg[1][2 * (WARP_M / 16) * (WARP_N / 16)];
      for (int init = 0; init < (2 * (WARP_M / 16) * (WARP_N / 16)); init++)
      {
        C_reg[0][init] = {0.0, 0.0, 0.0, 0.0};
      }
      if (WARP_K == 32)
      {
        MOE_W16A16_MARLIN_HIP_NN_DECODE_DOWN_kpack2_kernel<false, WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, WARP_M, WARP_N, WARP_K, STAGES, Element>(g_input, g_qweight, size_m, A_reg, B_reg, C_reg, warp_id, size_k, size_n, top_k, sorted_token_ids_offset, sorted_token_lens, expert_id, bidx, bidy, topk_weights);
      }
      else
      {
        MOE_W16A16_MARLIN_HIP_NN_DECODE_DOWN_kernel<false, WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, WARP_M, WARP_N, WARP_K, STAGES, Element>(g_input, g_qweight, size_m, A_reg, B_reg, C_reg, warp_id, size_k, size_n, top_k, sorted_token_ids_offset, sorted_token_lens, expert_id, bidx, bidy, topk_weights);
      }
      if (warp_k_id == 0)
      {
        const int real_n = size_n >> 4;
        if constexpr (USE_BPERMUTE)
        {
          using vec_u32_4 = __attribute__((__vector_size__(4 * sizeof(uint32_t)))) uint32_t;
#pragma unroll
          for (int m_tile = 0; m_tile < WARP_M / mfma_m; m_tile++)
          {
            const int sorted_token_id = sorted_token_ids_offset[std::min(bidx * BLOCK_SIZE_M + m_tile * mfma_m + row_id, int(sorted_token_lens - 1))];
            const int token_index = w16a16_ck_flat_id(sorted_token_id, top_k);
            const bool valid = w16a16_ck_valid_down(sorted_token_id, size_m, top_k);
            const float topk_weight_value = valid ? topk_weights[std::min(token_index, static_cast<int>(size_m - 1))] : 0.0f;
            Element *row_ptr = g_output + static_cast<uint64_t>(token_index) * real_n + warp_n_id * WARP_N * 2;
#pragma unroll
            for (int n_tile = 0; n_tile < WARP_N / mfma_n; n_tile++)
            {
              vec_u32_4 out_vec;
#pragma unroll
              for (int r = 0; r < 4; r++)
              {
                const float v0 = (C_reg[0][(m_tile * (WARP_N / mfma_n) + n_tile) * 2 + 0])[r] * topk_weight_value;
                const float v1 = (C_reg[0][(m_tile * (WARP_N / mfma_n) + n_tile) * 2 + 1])[r] * topk_weight_value;
                const uint32_t packed =
                    (static_cast<uint32_t>(w16_f32_to_f16<Element>(v1)) << 16) |
                    static_cast<uint32_t>(w16_f32_to_f16<Element>(v0));
                const uint32_t g0 = __builtin_amdgcn_ds_bpermute((row_id + 0) << 2, packed);
                const uint32_t g1 = __builtin_amdgcn_ds_bpermute((row_id + 16) << 2, packed);
                const uint32_t g2 = __builtin_amdgcn_ds_bpermute((row_id + 32) << 2, packed);
                const uint32_t g3 = __builtin_amdgcn_ds_bpermute((row_id + 48) << 2, packed);
                if (col_id == r)
                {
                  out_vec[0] = g0;
                  out_vec[1] = g1;
                  out_vec[2] = g2;
                  out_vec[3] = g3;
                }
              }
              const int col_off = n_tile * 32 + col_id * 8;
              if (valid && (bidy * BLOCK_SIZE_N + warp_n_id * WARP_N * 2 + col_off < real_n))
              {
                *reinterpret_cast<vec_u32_4 *>(row_ptr + col_off) = out_vec;
              }
            }
          }
        }
        else
        {
          using vec_bf16_2 = __attribute__((__vector_size__(2 * sizeof(uint16_t)))) unsigned short;
          for (int m_tile = 0; m_tile < WARP_M / mfma_m; m_tile++)
          {
            int sorted_token_id = sorted_token_ids_offset[std::min(bidx * BLOCK_SIZE_M + m_tile * mfma_m + row_id, int(sorted_token_lens - 1))];
            int token_index = w16a16_ck_flat_id(sorted_token_id, top_k);
            if (w16a16_ck_valid_down(sorted_token_id, size_m, top_k))
            {
              float topk_weight_value = (topk_weights + token_index)[0];
#pragma unroll
              for (int n_tile = 0; n_tile < WARP_N / mfma_n; n_tile++)
              {
                for (int i = 0; i < 4; i++)
                {
                  vec_bf16_2 D;
                  for (int j = 0; j < 2; j++)
                  {
                    (reinterpret_cast<uint16_t *>(&D))[j] = w16_f32_to_f16<Element>((C_reg[0][(m_tile * (WARP_N / mfma_n) + n_tile) * 2 + j])[i] * topk_weight_value);
                  }
                  *reinterpret_cast<vec_bf16_2 *>(&g_output[static_cast<uint64_t>(token_index) * real_n + warp_n_id * WARP_N * 2 + n_tile * 32 + col_id * 2 + i * 8]) = D;
                }
              }
            }
          }
        }
      }
    }

    template <
        typename Element,
        uint16_t WARP_NUM,
        uint16_t BLOCK_SIZE_M,
        uint16_t BLOCK_SIZE_N,
        uint16_t BLOCK_SIZE_K,
        uint16_t WARP_M,
        uint16_t WARP_N,
        uint16_t WARP_K,
        bool mul_topk_weight,
        bool tail_N_process>
    __attribute__((hcu_co_issue_vgpr_size(256)))
    __global__ void __launch_bounds__(1024) MOE_W16A16_MARLIN_HIP_NT_PREFILL_UP(
        const Element *__restrict__ input,
        const Element *__restrict__ qweight,
        Element *__restrict__ output,
        const float *__restrict__ topk_weights,
        const int32_t *__restrict__ sorted_token_ids,
        const int32_t *__restrict__ expert_ids,
        const int32_t *__restrict__ num_tokens_post_pad,
        uint32_t size_m,
        uint32_t size_n,
        uint32_t size_k,
        uint32_t size_kb,
        uint32_t sorted_token_lens,
        uint32_t top_k,
        uint32_t delta,
        uint32_t expert_num)
    {
      const int bidx = blockIdx.z; // m方向，分别在三个方向上都有block pid_m m方向分块,可以理解为按照专家或者专家对应的token来并行
      const int bidy = blockIdx.y; // n方向
      const int bidz = blockIdx.x;
      const int bytes_per_element = 2;
      const int marlin_warp_k = 16; // marlin weight tile: 16x32
      const int marlin_warp_n = 32;
      const int marlin_warp_size = marlin_warp_k * marlin_warp_n;
      const int marlin_stride_b = size_n * bytes_per_element;
      const int real_size_n = (size_n * size_kb) / size_k;

      if (bidx * BLOCK_SIZE_M >= num_tokens_post_pad[0])
        return; // 对于无效的block,直接返回
      if (!w16a16_ck_valid_up(sorted_token_ids[bidx * BLOCK_SIZE_M], size_m, top_k))
        return; // 对于无效的block,直接返回

      constexpr int STAGES = BLOCK_SIZE_K / WARP_K; // 1
      const uint32_t delta_bidx = bidx / delta;
      const int32_t expert_id = expert_ids[delta_bidx]; // 专家的索引

      if (expert_id >= expert_num || expert_id < 0)
        return;

      const uint64_t expert_offset = ((uint64_t)size_n) * size_kb * expert_id;                                  // 这个是对应专家的weight偏移
      const uint64_t qweight_offset = expert_offset + bidy * (BLOCK_SIZE_N / marlin_warp_n) * marlin_warp_size; // 具体偏移到对应专家的weight的某一个小的分块

      const uint32_t output_offset = bidy * BLOCK_SIZE_N;
      auto g_qweight = qweight + qweight_offset;
      auto g_input = input;

      Element *g_output;
      extern __shared__ uint8_t smem[];                                    // 声明lds信息
      Element *input_lds = (Element *)&(smem);                             // 输入lds首地址,首地址开始分配给input
      Element *qweight_lds = input_lds + STAGES * (BLOCK_SIZE_M * WARP_K); // 按照最简单的方式分块
      uint16_t *output_lds = (uint16_t *)&(smem);                          // 重复使用lds,留给output_lds

      g_output = output + output_offset;

      constexpr int mfma_m = 16;
      constexpr int mfma_n = 16;
      constexpr int mfma_k = 16;

      int warp_id_vec = threadIdx.x / 64;
      int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec);
      int lane_id = threadIdx.x & 63;
      int row_id = lane_id % 16;
      int col_id = lane_id / 16;

      const int warp_n_num = BLOCK_SIZE_N / WARP_N;

      int warp_n_id = warp_id % warp_n_num; // 0
      int warp_m_id = warp_id / warp_n_num; // 0
      constexpr int dwordx4_num_elements = 8;
      constexpr int N_thread = BLOCK_SIZE_N / dwordx4_num_elements; // N方向需要的线程数 使用dwordx4即8个bf16
      const int m_num_threads = 64 / N_thread;                      // 要求BLOCK_SIZE_N <= 512
      const int n_num_threads = 64 / m_num_threads;
      const int m_thread_idx = lane_id / n_num_threads;
      const int n_thread_idx = lane_id & (n_num_threads - 1);

      const int *sorted_token_ids_offset = sorted_token_ids;

      w16_union_vec<Element, 4> A_reg[WARP_M / mfma_m * STAGES][WARP_K / mfma_k];
      w16_union_vec<Element, 8> B_reg[WARP_N / marlin_warp_n][WARP_K / marlin_warp_k];

      floatx4 C_reg[1][(WARP_M / 16) * (WARP_N / 16)] = {0, 0, 0, 0};
      int token_index_arr[BLOCK_SIZE_M / (m_num_threads * WARP_NUM)];
#pragma unroll
      for (int m_idx = 0; m_idx < BLOCK_SIZE_M / (m_num_threads * WARP_NUM); m_idx++)
      {
        const int token_index = w16a16_ck_flat_id(sorted_token_ids[std::min(bidx * BLOCK_SIZE_M + m_idx * m_num_threads * WARP_NUM + warp_id * m_num_threads + m_thread_idx, int(sorted_token_lens - 1))], top_k);
        token_index_arr[m_idx] = token_index;
      }

      if (tail_N_process)
      {
        MOE_W16A16_MARLIN_HIP_NT_prefill_kernel_remainder<false, 0, 0, WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, WARP_M, WARP_N, WARP_K, STAGES, Element>(g_input, g_qweight, input_lds, qweight_lds, size_m, A_reg, B_reg, C_reg, warp_id, size_k, size_n, top_k, sorted_token_ids_offset, sorted_token_lens, expert_id, bidx, bidy);
      }
      else
      {
        MOE_W16A16_MARLIN_HIP_NT_prefill_kernel<false, 0, 0, WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, WARP_M, WARP_N, WARP_K, STAGES, Element>(g_input, g_qweight, input_lds, qweight_lds, size_m, A_reg, B_reg, C_reg, warp_id, size_k, size_n, top_k, sorted_token_ids_offset, sorted_token_lens, expert_id, bidx);
      }

#pragma unroll
      for (int min_tile_m = 0; min_tile_m < WARP_M / mfma_m; min_tile_m++)
      {
#pragma unroll
        for (int min_tile_n = 0; min_tile_n < WARP_N / marlin_warp_n; min_tile_n++)
        {
#pragma unroll
          for (int n_tile = 0; n_tile < marlin_warp_n / mfma_n; n_tile++)
          {
#pragma unroll
            for (int reg_id = 0; reg_id < 4; reg_id++)
            {
              float value = C_reg[0][min_tile_m * ((WARP_N / marlin_warp_n) * (marlin_warp_n / mfma_n)) + min_tile_n * (marlin_warp_n / mfma_n) + n_tile][reg_id];
              int index = warp_m_id * WARP_M * BLOCK_SIZE_N + min_tile_m * mfma_m * BLOCK_SIZE_N + min_tile_n * marlin_warp_n + warp_n_id * WARP_N + (lane_id & 15) * BLOCK_SIZE_N +
                          reg_id * (marlin_warp_n / mfma_n) * 4 + (lane_id / 16) * (marlin_warp_n / mfma_n) + n_tile + (min_tile_m * mfma_m + warp_m_id * WARP_M + (lane_id % 16)) / 2 * 2 /*padding*/; // + (lane_id & 15 )/2 * 2/*padding*/

              output_lds[index] = w16_f32_to_f16<Element>(value);
            }
          }
        }
      }

      __syncthreads();

      {

        using vec_bf16_8 = __attribute__((__vector_size__(8 * sizeof(uint16_t)))) unsigned short;
#pragma unroll
        for (int m_idx = 0; m_idx < BLOCK_SIZE_M; m_idx += m_num_threads * WARP_NUM)
        {
          const int32_t token_index = token_index_arr[m_idx / (m_num_threads * WARP_NUM)];
#pragma unroll
          for (int n_idx = 0; n_idx < BLOCK_SIZE_N; n_idx += n_num_threads * dwordx4_num_elements)
          {
            if ((token_index < size_m * top_k) && (bidy * BLOCK_SIZE_N + n_idx + n_thread_idx * dwordx4_num_elements < (size_n >> 4)))
            {
              *reinterpret_cast<vec_bf16_8 *>(&g_output[token_index * real_size_n + n_idx + n_thread_idx * dwordx4_num_elements]) =
                  *reinterpret_cast<vec_bf16_8 *>(&output_lds[(m_idx + m_thread_idx + warp_id * m_num_threads) * BLOCK_SIZE_N + n_idx + n_thread_idx * dwordx4_num_elements + (m_idx + m_thread_idx + warp_id * m_num_threads) / 2 * 2 /*padding*/]);
            }
          }
        }
      }
    }

    template <
        typename Element,
        uint16_t WARP_NUM,
        uint16_t BLOCK_SIZE_M,
        uint16_t BLOCK_SIZE_N,
        uint16_t BLOCK_SIZE_K,
        uint16_t WARP_M,
        uint16_t WARP_N,
        uint16_t WARP_K,
        bool mul_topk_weight,
        bool tail_k_process> // true
    __attribute__((hcu_co_issue_vgpr_size(256)))
    __global__ void __launch_bounds__(1024) MOE_W16A16_MARLIN_HIP_NT_PREFILL_DOWN(
        const Element *__restrict__ input,
        const Element *__restrict__ qweight,
        Element *__restrict__ output,
        const float *__restrict__ topk_weights,
        const int32_t *__restrict__ sorted_token_ids,
        const int32_t *__restrict__ expert_ids,
        const int32_t *__restrict__ num_tokens_post_pad,
        uint32_t size_m,
        uint32_t size_n,
        uint32_t size_k,
        uint32_t size_kb,
        uint32_t sorted_token_lens,
        uint32_t top_k,
        uint32_t delta)
    {
      const int bidx = blockIdx.z; // 分别在三个方向上都有block pid_m m方向分块,可以理解为按照专家或者专家对应的token来并行
      const int bidy = blockIdx.y; // pid_n
      const int bidz = blockIdx.x; // pid_k
      const int bytes_per_element = 2;
      const int marlin_warp_k = 16; // marlin weight tile: 16x32
      const int marlin_warp_n = 32;
      const int marlin_warp_size = marlin_warp_k * marlin_warp_n;
      const int marlin_stride_b = size_n * bytes_per_element;
      const int real_size_n = (size_n * size_kb) / size_k;

      if (bidx * BLOCK_SIZE_M >= num_tokens_post_pad[0] || !w16a16_ck_valid_down(sorted_token_ids[bidx * BLOCK_SIZE_M], size_m, top_k))
        return; // 对于无效的block,直接返回,num_tokens_post_pad[0]=10144

      const int STAGES = BLOCK_SIZE_K / WARP_K; // 采用两stage
      const uint32_t delta_bidx = bidx / delta;
      const int32_t expert_id = expert_ids[delta_bidx];                                                         // 专家的索引
      const uint64_t expert_offset = ((uint64_t)size_n) * size_kb * expert_id;                                  // 这个是对应专家的weight偏移
      const uint64_t qweight_offset = expert_offset + bidy * (BLOCK_SIZE_N / marlin_warp_n) * marlin_warp_size; // 具体偏移到对应专家的weight的某一个小的分块
      const uint32_t output_offset = bidy * BLOCK_SIZE_N;                                                       // 计算之后是mxn,这应该是计算输出n方向的位置

      auto g_input = input;
      Element *g_output;
      g_output = output + output_offset;

      constexpr int mfma_m = 16;
      constexpr int mfma_n = 16;
      constexpr int mfma_k = 16;

      int warp_id_vec = threadIdx.x / 64;                        // warp id in a block
      int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec); // 用于对warp id直接进行广播，不同一个block中的每个线程都去计算threadIdx.x / 64
      int lane_id = threadIdx.x & 63;                            // thread_id
      int row_id = lane_id % 16;
      int col_id = lane_id / 16;
      const int warp_n_num = BLOCK_SIZE_N / WARP_N;
      const int warp_m_num = WARP_NUM / warp_n_num;
      const int warps_m_once = warp_m_num * mfma_m;
      int warp_n_id = warp_id % warp_n_num;
      int warp_m_id = warp_id / warp_n_num;
      constexpr int dwordx4_num_elements = 8;
      constexpr int N_thread = BLOCK_SIZE_N / dwordx4_num_elements; // N方向需要的线程数 使用dwordx4即8个bf16
      const int m_num_threads = 64 / N_thread;                      // 要求BLOCK_SIZE_N <= 512
      const int n_num_threads = 64 / m_num_threads;
      const int m_thread_idx = lane_id / n_num_threads;
      const int n_thread_idx = lane_id & (n_num_threads - 1);
      const int write_out_m_size_once = m_num_threads * WARP_NUM; // layout: warp_numx1
      const int stride_in_mfma = mfma_m / write_out_m_size_once;

      extern __shared__ uint8_t smem[];                                    // 声明lds信息
      Element *input_lds = (Element *)&(smem);                             // 输入lds首地址,首地址开始分配给input
      Element *qweight_lds = input_lds + STAGES * (BLOCK_SIZE_M * WARP_K); // 按照最简单的方式分块
      uint16_t *output_lds = (uint16_t *)&(smem);                          // 重复使用lds,留给output_lds

      const int *sorted_token_ids_offset = sorted_token_ids;

      w16_union_vec<Element, 4> A_reg[WARP_M / mfma_m * STAGES][WARP_K / mfma_k]; //
      w16_union_vec<Element, 8> B_reg[WARP_N / marlin_warp_n][WARP_K / marlin_warp_k];

      auto g_qweight = qweight + qweight_offset;

      floatx4 C_reg[1][(WARP_M / 16) * (WARP_N / 16)] = {0, 0, 0, 0};

      float weight_value_arr[WARP_M / mfma_m];
      int token_index_arr[BLOCK_SIZE_M / write_out_m_size_once];

      if (stride_in_mfma == 0)
      {
#pragma unroll // warp_m_num > 1 eg: warp_m_num = 2 m方向的warp一次可以产生2个mfma_m的数据，并且间隔WARP_M
        for (int m_idx = 0; m_idx < BLOCK_SIZE_M / write_out_m_size_once; m_idx++)
        {
          const int block_m_idx = m_idx * mfma_m + ((warp_id * m_num_threads + m_thread_idx) / mfma_m) * WARP_M + ((warp_id * m_num_threads + m_thread_idx) % mfma_m);
          const int token_index = w16a16_ck_flat_id(sorted_token_ids[std::min(bidx * BLOCK_SIZE_M + block_m_idx, int(sorted_token_lens - 1))], top_k);
          token_index_arr[m_idx] = token_index;
        }
      }
      else
      {
#pragma unroll // warp_m_num == 1
        for (int m_idx = 0; m_idx < BLOCK_SIZE_M / mfma_m; m_idx++)
        {
#pragma unroll
          for (int m_mfma_idx = 0; m_mfma_idx < mfma_m / write_out_m_size_once; m_mfma_idx++)
          {
            const int block_m_idx = m_idx * mfma_m + m_mfma_idx * write_out_m_size_once + ((warp_id * m_num_threads + m_thread_idx) / mfma_m) * WARP_M + ((warp_id * m_num_threads + m_thread_idx) % mfma_m);
            const int token_index = w16a16_ck_flat_id(sorted_token_ids[std::min(bidx * BLOCK_SIZE_M + block_m_idx, int(sorted_token_lens - 1))], top_k);
            token_index_arr[m_idx * (mfma_m / write_out_m_size_once) + m_mfma_idx] = token_index;
          }
        }
      }

#pragma unroll
      for (int idx = 0; idx < WARP_M / mfma_m; idx++)
      {
        int sorted_token_id = sorted_token_ids_offset[std::min(bidx * BLOCK_SIZE_M + warp_m_id * WARP_M + idx * mfma_m + row_id, int(sorted_token_lens - 1))];
        int token_index = w16a16_ck_flat_id(sorted_token_id, top_k);
        int token_index_safe = std::min(token_index, int(size_m * top_k - 1));
        weight_value_arr[idx] = w16a16_ck_valid_down(sorted_token_id, size_m, top_k) ? topk_weights[token_index_safe] : 0.0f;
      }

      if (BLOCK_SIZE_K == WARP_K)
        MOE_W16A16_MARLIN_HIP_NT_prefill_kernel_DOWN_Blocksizek32_weight_bypass_lds<false, 0, 0, WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, WARP_M, WARP_N, WARP_K, STAGES, tail_k_process, Element>(g_input, g_qweight, input_lds, qweight_lds, size_m, A_reg, B_reg, C_reg, warp_id, size_k, size_n, top_k, sorted_token_ids_offset, sorted_token_lens, expert_id, bidx, bidy);
      else
      {
        MOE_W16A16_MARLIN_HIP_NT_prefill_kernel_DOWN<false, 0, 0, WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, WARP_M, WARP_N, WARP_K, STAGES, tail_k_process, Element>(g_input, g_qweight, input_lds, qweight_lds, size_m, A_reg, B_reg, C_reg, warp_id, size_k, size_n, top_k, sorted_token_ids_offset, sorted_token_lens, expert_id, bidx, bidy);
      }
#pragma unroll
      for (int min_tile_m = 0; min_tile_m < WARP_M / mfma_m; min_tile_m++)
      {
        float weight_value = weight_value_arr[min_tile_m];
#pragma unroll
        for (int min_tile_n = 0; min_tile_n < WARP_N / marlin_warp_n; min_tile_n++)
        {
#pragma unroll
          for (int n_tile = 0; n_tile < marlin_warp_n / mfma_n; n_tile++)
          {
#pragma unroll
            for (int reg_id = 0; reg_id < 4; reg_id++)
            {
              float value = C_reg[0][min_tile_m * ((WARP_N / marlin_warp_n) * (marlin_warp_n / mfma_n)) + min_tile_n * (marlin_warp_n / mfma_n) + n_tile][reg_id] * weight_value;
              int index = warp_m_id * mfma_m * BLOCK_SIZE_N + min_tile_n * marlin_warp_n + warp_n_id * WARP_N + (lane_id & 15) * BLOCK_SIZE_N +
                          reg_id * (marlin_warp_n / mfma_n) * 4 + (lane_id / 16) * (marlin_warp_n / mfma_n) + n_tile + (warp_m_id * mfma_m + (lane_id % 16)) / 2 * 2 /*padding*/; // + (lane_id & 15 )/2 * 2/*padding*/
              output_lds[index] = w16_f32_to_f16<Element>(value);
            }
          }
        }
        __syncthreads();
        using vec_bf16_8 = __attribute__((__vector_size__(8 * sizeof(uint16_t)))) unsigned short;
#pragma unroll
        for (int m_mfma_idx = 0; m_mfma_idx < warps_m_once; m_mfma_idx += write_out_m_size_once)
        {
          const int32_t token_index = token_index_arr[min_tile_m * (warps_m_once / write_out_m_size_once) + (m_mfma_idx / write_out_m_size_once)];
#pragma unroll
          for (int n_idx = 0; n_idx < BLOCK_SIZE_N; n_idx += n_num_threads * dwordx4_num_elements)
          {
            if (token_index < size_m)
            {
              *reinterpret_cast<vec_bf16_8 *>(&g_output[token_index * real_size_n + n_idx + n_thread_idx * dwordx4_num_elements]) =
                  *reinterpret_cast<vec_bf16_8 *>(&output_lds[(m_mfma_idx + m_thread_idx + warp_id * m_num_threads) * BLOCK_SIZE_N + n_idx + n_thread_idx * dwordx4_num_elements + (m_mfma_idx + m_thread_idx + warp_id * m_num_threads) / 2 * 2 /*padding*/]);
            }
          }
        }
        lgkmcnt_wait_barrier(0);
      }
    }

    /****************************************marlin layout launch*************************************************/
    template <int BLOCK_SIZE_M, int BLOCK_SIZE_N, int BLOCK_SIZE_K, int WARP_M, int WARP_N, int WARP_K, typename T, bool USE_BPERMUTE = false>
    void launch_MOE_W16A16_MARLIN_HIP_NN_DECODE_DOWN(const GemmParams3<T> &params)
    {

      constexpr int kwarp = BLOCK_SIZE_K / WARP_K;
      constexpr int nwarp = BLOCK_SIZE_N / (WARP_N * 2);
      constexpr int WARP_NUM = kwarp * nwarp;
      const bool mul_topk_weight = true;
      dim3 blockDim, gridDim;
      blockDim.x = WARP_NUM * 64;
      blockDim.y = 1;
      blockDim.z = 1;

      gridDim.z = std::min(DIVIDE(params.sorted_token_lens, BLOCK_SIZE_M), params.size_m * params.delta); // m方向
      gridDim.y = DIVIDE(params.size_n, 16 * BLOCK_SIZE_N);                                               // n方向
      gridDim.x = 1;                                                                                      // k方向

      constexpr int lds_size = (kwarp > 1) ? (kwarp - 1) * nwarp * (WARP_N / 16) * 33 * 16 * 4 : 0;
      const hipStream_t stream = at::cuda::getCurrentHIPStream();

      MOE_W16A16_MARLIN_HIP_NN_DECODE_DOWN<T, WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, WARP_M, WARP_N, WARP_K,
                                           mul_topk_weight, USE_BPERMUTE><<<gridDim, blockDim, lds_size, stream>>>(
          params.ptr_A,
          params.ptr_B0,
          params.ptr_C,
          params.topk_weights,
          params.sorted_token_ids,
          params.expert_ids,
          params.num_tokens_post_pad_ptr,
          params.size_m,
          params.size_n,
          params.size_k,
          params.size_kofb,
          params.sorted_token_lens,
          params.top_k,
          params.delta,
          params.expert_num);

      auto err = cudaGetLastError();
      if (err != cudaSuccess)
      {
        printf("CUDA error in gemm1: %s\n", cudaGetErrorString(err));
      }
    }

    // General fused GEMM1 + SiLU_and_Mul Decode kernel (works for any E, K, N_inter%32==0, M, topk, zero weight layout change)
    template <
        typename Element,
        uint16_t WARP_NUM,
        uint16_t BLOCK_SIZE_M,
        uint16_t BLOCK_SIZE_N_HALF,
        uint16_t BLOCK_SIZE_K,
        uint16_t WARP_M,
        uint16_t WARP_N_HALF,
        uint16_t WARP_K,
        bool USE_BPERMUTE = false>
    __attribute__((hcu_co_issue_vgpr_size(256)))
    __global__ void __launch_bounds__(WARP_NUM * 64) MOE_W16A16_MARLIN_HIP_NN_DECODE_UP_SILU(
        const Element *__restrict__ input,
        const Element *__restrict__ qweight,
        Element *__restrict__ output,
        const int32_t *__restrict__ sorted_token_ids,
        const int32_t *__restrict__ expert_ids,
        const int32_t *__restrict__ num_tokens_post_pad,
        uint32_t size_m,
        uint32_t size_n,
        uint32_t size_k,
        uint32_t size_kb,
        uint32_t sorted_token_lens,
        uint32_t top_k,
        uint32_t delta,
        uint32_t expert_num)
    {
      const int bidx = blockIdx.z;
      const int bidy = blockIdx.y;

      if (bidx * BLOCK_SIZE_M >= num_tokens_post_pad[0])
        return;
      if (!w16a16_ck_valid_up(sorted_token_ids[bidx * BLOCK_SIZE_M], size_m, top_k))
        return;

      const uint32_t delta_bidx = bidx / delta;
      const int32_t expert_id = expert_ids[delta_bidx];
      if (expert_id >= static_cast<int32_t>(expert_num) || expert_id < 0)
        return;

      constexpr int MFMA_M = 16;
      constexpr int MFMA_N = 16;
      constexpr int MFMA_K = 16;
      constexpr int warp_n_num = BLOCK_SIZE_N_HALF / (WARP_N_HALF * 2);
      constexpr int warp_k_num = BLOCK_SIZE_K / WARP_K;
      constexpr int NT = WARP_N_HALF / MFMA_N;
      constexpr int MT = WARP_M / MFMA_M;
      constexpr int B_stride_k = WARP_K / 16;

      const int warp_id = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
      const int lane_id = threadIdx.x & 63;
      const int row_id = lane_id & 15;
      const int col_id = lane_id >> 4;
      const int warp_k_id = warp_id % warp_k_num;
      const int warp_n_id = warp_id / warp_k_num;

      const uint32_t half_size_n = size_n >> 1;
      const uint32_t real_half_n = size_n >> 5;
      if (bidy * BLOCK_SIZE_N_HALF * 16 + warp_n_id * NT * 512 >= half_size_n)
        return;

      const uint64_t expert_offset = static_cast<uint64_t>(size_n) * size_kb * expert_id;
      const uint64_t gate_offset = expert_offset + static_cast<uint64_t>(bidy) * BLOCK_SIZE_N_HALF * 16;
      const Element *g_qweight_gate = qweight + gate_offset;
      const Element *g_qweight_up = g_qweight_gate + half_size_n;
      Element *g_output = output + static_cast<uint64_t>(bidy) * BLOCK_SIZE_N_HALF;

      f16_vec<WARP_K / 4, Element> A_reg[MT][2];
      f16_vec<WARP_K / 2, Element> Bg_reg[NT][2];
      f16_vec<WARP_K / 2, Element> Bu_reg[NT][2];
      floatx4 Cg_reg[MT * NT * 2];
      floatx4 Cu_reg[MT * NT * 2];
#pragma unroll
      for (int idx = 0; idx < MT * NT * 2; ++idx)
      {
        Cg_reg[idx] = {0.0f, 0.0f, 0.0f, 0.0f};
        Cu_reg[idx] = {0.0f, 0.0f, 0.0f, 0.0f};
      }

      int g_row_A[MT];
#pragma unroll
      for (int m_tile = 0; m_tile < MT; ++m_tile)
      {
        int s_idx = sorted_token_ids[std::min(bidx * BLOCK_SIZE_M + m_tile * MFMA_M + row_id, int(sorted_token_lens - 1))];
        g_row_A[m_tile] = w16a16_ck_token_clamped(s_idx, size_m) * size_k + warp_k_id * WARP_K + col_id * (WARP_K / 4);
      }

      int g_row_B[NT];
#pragma unroll
      for (int n_tile = 0; n_tile < NT; ++n_tile)
      {
        g_row_B[n_tile] = warp_k_id * B_stride_k * size_n + (warp_n_id * NT + n_tile) * 512 + row_id * 8 + (col_id & 1) * 256 + (col_id >> 1) * size_n;
      }

      auto load_stage = [&](int stage, int iter)
      {
        const int k_base_A = iter * warp_k_num * WARP_K;
        const int k_base_B = iter * warp_k_num * B_stride_k * size_n;
#pragma unroll
        for (int m_tile = 0; m_tile < MT; ++m_tile)
        {
#pragma unroll
          for (int k_tile = 0; k_tile < WARP_K / MFMA_K / 2; ++k_tile)
          {
            A_reg[m_tile][stage].floatx4_array[k_tile] =
                *reinterpret_cast<const floatx4 *>(input + g_row_A[m_tile] + k_base_A + k_tile * 16);
          }
        }
#pragma unroll
        for (int n_tile = 0; n_tile < NT; ++n_tile)
        {
#pragma unroll
          for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile)
          {
            const int off = k_base_B + g_row_B[n_tile] + k_tile * 128;
            Bg_reg[n_tile][stage].floatx4_array[k_tile] = *reinterpret_cast<const floatx4 *>(g_qweight_gate + off);
            Bu_reg[n_tile][stage].floatx4_array[k_tile] = *reinterpret_cast<const floatx4 *>(g_qweight_up + off);
          }
        }
      };

      auto compute_stage = [&](int stage)
      {
#pragma unroll
        for (int m_tile = 0; m_tile < MT; ++m_tile)
        {
#pragma unroll
          for (int n_tile = 0; n_tile < NT; ++n_tile)
          {
#pragma unroll
            for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile)
            {
              const auto a_val = *reinterpret_cast<const typename w16_vec<Element, 4>::type *>(
                  &A_reg[m_tile][stage].floatx2_f16_array[k_tile]);
#pragma unroll
              for (int np = 0; np < 2; ++np)
              {
                const int c_idx = (m_tile * NT + n_tile) * 2 + np;
                Cg_reg[c_idx] = mmac<Element>(
                    a_val,
                    *reinterpret_cast<const typename w16_vec<Element, 4>::type *>(
                        &Bg_reg[n_tile][stage].floatx2_f16_array[2 * k_tile + np]),
                    Cg_reg[c_idx]);
                Cu_reg[c_idx] = mmac<Element>(
                    a_val,
                    *reinterpret_cast<const typename w16_vec<Element, 4>::type *>(
                        &Bu_reg[n_tile][stage].floatx2_f16_array[2 * k_tile + np]),
                    Cu_reg[c_idx]);
              }
            }
          }
        }
      };

      const int itk = size_k / (warp_k_num * WARP_K);
      if (itk > 0)
      {
        load_stage(0, 0);
        int i = 1;
        for (; i < itk; i += 2)
        {
          load_stage(1, i);
          compute_stage(0);
          if (i + 1 < itk)
          {
            load_stage(0, i + 1);
          }
          compute_stage(1);
        }
        if ((i - 1) < itk)
        {
          compute_stage(0);
        }
      }

      const int k_block = warp_k_num * WARP_K;
      if (size_k % k_block != 0)
      {
        if (itk * k_block + warp_k_id * WARP_K < static_cast<int>(size_k))
        {
          load_stage(0, itk);
          compute_stage(0);
        }
      }

      extern __shared__ float out_smemf[];
      if constexpr (warp_k_num > 1)
      {
        constexpr int lineoffset = 33;
        constexpr int slice_elems = (warp_k_num - 1) * warp_n_num * NT * lineoffset * 16;
#pragma unroll
        for (int m_tile = 0; m_tile < MT; ++m_tile)
        {
          if (warp_k_id > 0)
          {
#pragma unroll
            for (int n_tile = 0; n_tile < NT; ++n_tile)
            {
              const int base = (warp_k_id - 1 + (warp_n_id * NT + n_tile) * (warp_k_num - 1)) * lineoffset * 16 + row_id * lineoffset + col_id * 8;
#pragma unroll
              for (int np = 0; np < 2; ++np)
              {
                const int c_idx = (m_tile * NT + n_tile) * 2 + np;
                *reinterpret_cast<floatx4 *>(out_smemf + base + np * 4) = Cg_reg[c_idx];
                *reinterpret_cast<floatx4 *>(out_smemf + slice_elems + base + np * 4) = Cu_reg[c_idx];
              }
            }
          }
          __syncthreads();
          if (warp_k_id == 0)
          {
#pragma unroll
            for (int n_tile = 0; n_tile < NT; ++n_tile)
            {
#pragma unroll
              for (int kt = 0; kt < warp_k_num - 1; ++kt)
              {
                const int base = (kt + (warp_n_id * NT + n_tile) * (warp_k_num - 1)) * lineoffset * 16 + row_id * lineoffset + col_id * 8;
#pragma unroll
                for (int np = 0; np < 2; ++np)
                {
                  const int c_idx = (m_tile * NT + n_tile) * 2 + np;
                  floatx4 tg = *reinterpret_cast<floatx4 *>(out_smemf + base + np * 4);
                  floatx4 tu = *reinterpret_cast<floatx4 *>(out_smemf + slice_elems + base + np * 4);
#pragma unroll
                  for (int r = 0; r < 4; ++r)
                  {
                    Cg_reg[c_idx][r] += tg[r];
                    Cu_reg[c_idx][r] += tu[r];
                  }
                }
              }
            }
          }
          if constexpr (WARP_M > MFMA_M)
          {
            __syncthreads();
          }
        }
      }

      if (warp_k_id == 0)
      {
        auto silu_mul = [](float g, float u) -> float
        {
          return (g / (1.0f + __expf(-g))) * u;
        };
        if constexpr (USE_BPERMUTE)
        {
          using vec_u32_4 = __attribute__((__vector_size__(4 * sizeof(uint32_t)))) uint32_t;
#pragma unroll
          for (int m_tile = 0; m_tile < MT; ++m_tile)
          {
            const int s_id = sorted_token_ids[std::min(bidx * BLOCK_SIZE_M + m_tile * MFMA_M + row_id, int(sorted_token_lens - 1))];
            const int token_index = w16a16_ck_flat_id(s_id, top_k);
            const bool valid = w16a16_ck_valid_up(s_id, size_m, top_k);
            Element *row_ptr = g_output + static_cast<uint64_t>(token_index) * real_half_n + warp_n_id * WARP_N_HALF * 2;
#pragma unroll
            for (int n_tile = 0; n_tile < NT; ++n_tile)
            {
              vec_u32_4 out_vec;
#pragma unroll
              for (int r = 0; r < 4; ++r)
              {
                const int c0 = (m_tile * NT + n_tile) * 2 + 0;
                const int c1 = (m_tile * NT + n_tile) * 2 + 1;
                const float v0 = silu_mul(Cg_reg[c0][r], Cu_reg[c0][r]);
                const float v1 = silu_mul(Cg_reg[c1][r], Cu_reg[c1][r]);
                const uint32_t packed =
                    (static_cast<uint32_t>(w16_f32_to_f16<Element>(v1)) << 16) |
                    static_cast<uint32_t>(w16_f32_to_f16<Element>(v0));
                const uint32_t g0 = __builtin_amdgcn_ds_bpermute((row_id + 0) << 2, packed);
                const uint32_t g1 = __builtin_amdgcn_ds_bpermute((row_id + 16) << 2, packed);
                const uint32_t g2 = __builtin_amdgcn_ds_bpermute((row_id + 32) << 2, packed);
                const uint32_t g3 = __builtin_amdgcn_ds_bpermute((row_id + 48) << 2, packed);
                if (col_id == r)
                {
                  out_vec[0] = g0;
                  out_vec[1] = g1;
                  out_vec[2] = g2;
                  out_vec[3] = g3;
                }
              }
              const int col_off = n_tile * 32 + col_id * 8;
              if (valid && (bidy * BLOCK_SIZE_N_HALF + warp_n_id * WARP_N_HALF * 2 + col_off < static_cast<int>(real_half_n)))
              {
                *reinterpret_cast<vec_u32_4 *>(row_ptr + col_off) = out_vec;
              }
            }
          }
        }
        else
        {
          using vec_bf16_2 = __attribute__((__vector_size__(2 * sizeof(uint16_t)))) uint16_t;
#pragma unroll
          for (int m_tile = 0; m_tile < MT; ++m_tile)
          {
            const int s_id = sorted_token_ids[std::min(bidx * BLOCK_SIZE_M + m_tile * MFMA_M + row_id, int(sorted_token_lens - 1))];
            const int token_index = w16a16_ck_flat_id(s_id, top_k);
            if (w16a16_ck_valid_up(s_id, size_m, top_k))
            {
              Element *row_ptr = g_output + static_cast<uint64_t>(token_index) * real_half_n + warp_n_id * WARP_N_HALF * 2;
#pragma unroll
              for (int n_tile = 0; n_tile < NT; ++n_tile)
              {
#pragma unroll
                for (int r = 0; r < 4; ++r)
                {
                  vec_bf16_2 D;
#pragma unroll
                  for (int np = 0; np < 2; ++np)
                  {
                    const int c_idx = (m_tile * NT + n_tile) * 2 + np;
                    const float val = silu_mul(Cg_reg[c_idx][r], Cu_reg[c_idx][r]);
                    reinterpret_cast<uint16_t *>(&D)[np] = w16_f32_to_f16<Element>(val);
                  }
                  *reinterpret_cast<vec_bf16_2 *>(row_ptr + n_tile * 32 + col_id * 2 + r * 8) = D;
                }
              }
            }
          }
        }
      }
    }

    template <int BLOCK_SIZE_M, int BLOCK_SIZE_N_HALF, int BLOCK_SIZE_K, int WARP_M, int WARP_N_HALF, int WARP_K, typename T, bool USE_BPERMUTE = false>
    void launch_MOE_W16A16_MARLIN_HIP_NN_DECODE_UP_SILU(const GemmParams3<T> &params)
    {
      constexpr int kwarp = BLOCK_SIZE_K / WARP_K;
      constexpr int nwarp = BLOCK_SIZE_N_HALF / (WARP_N_HALF * 2);
      constexpr int WARP_NUM = kwarp * nwarp;

      dim3 blockDim, gridDim;
      blockDim.x = WARP_NUM * 64;
      blockDim.y = 1;
      blockDim.z = 1;

      const uint32_t half_size_n = params.size_n >> 1;
      gridDim.z = std::min(DIVIDE(params.sorted_token_lens, BLOCK_SIZE_M), params.size_m * params.top_k);
      gridDim.y = DIV_ceil(half_size_n, 16 * BLOCK_SIZE_N_HALF);
      gridDim.x = 1;

      constexpr int lds_size = (kwarp > 1) ? 2 * (kwarp - 1) * nwarp * (WARP_N_HALF / 16) * 33 * 16 * 4 : 0;
      const hipStream_t stream = at::cuda::getCurrentHIPStream();
      MOE_W16A16_MARLIN_HIP_NN_DECODE_UP_SILU<T, WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N_HALF, BLOCK_SIZE_K, WARP_M, WARP_N_HALF, WARP_K, USE_BPERMUTE>
          <<<gridDim, blockDim, lds_size, stream>>>(
              params.ptr_A,
              params.ptr_B0,
              params.ptr_C,
              params.sorted_token_ids,
              params.expert_ids,
              params.num_tokens_post_pad_ptr,
              params.size_m,
              params.size_n,
              params.size_k,
              params.size_kofb,
              params.sorted_token_lens,
              params.top_k,
              params.delta,
              params.expert_num);
      auto err = cudaGetLastError();
      if (err != cudaSuccess)
      {
        printf("CUDA error in gemm1 silu fused: %s\n", cudaGetErrorString(err));
      }
    }

    template <
        typename Element,
        uint16_t WARP_NUM,
        uint16_t BLOCK_SIZE_M,
        uint16_t BLOCK_SIZE_N,
        uint16_t BLOCK_SIZE_K,
        uint16_t WARP_M,
        uint16_t WARP_N,
        uint16_t WARP_K,
        uint16_t N_LOOP,
        uint16_t STATIC_K,
        uint16_t STATIC_N,
        uint16_t STATIC_OUTPUT_N,
        uint16_t STATIC_LOOP_K,
        uint16_t CACHE_MODE,
        bool FUSE_NTILE2,
        bool mul_topk_weight>
    __global__ void __launch_bounds__(1024) MOE_W16A16_MARLIN_HIP_NN_DECODE_UP_TOPK1_NLOOP(
        const Element *__restrict__ input,
        const Element *__restrict__ qweight,
        Element *__restrict__ output,
        const float *__restrict__ topk_weights,
        const int32_t *__restrict__ sorted_token_ids,
        const int32_t *__restrict__ expert_ids,
        const int32_t *__restrict__ num_tokens_post_pad,
        uint32_t size_m,
        uint32_t size_n,
        uint32_t size_k,
        uint32_t size_kb,
        uint32_t sorted_token_lens,
        uint32_t top_k,
        uint32_t delta,
        uint32_t expert_num)
    {
      const int bidx = blockIdx.z;
      const int bidy_base = blockIdx.y;
      if (top_k != 1 || bidx * BLOCK_SIZE_M >= num_tokens_post_pad[0])
        return;

      constexpr int STAGES = 2;
      const uint32_t delta_bidx = bidx / delta;
      const int32_t expert_id = expert_ids[delta_bidx];
      if (expert_id >= expert_num || expert_id < 0)
        return;

      constexpr int mfma_m = 16;
      constexpr int mfma_n = 16;
      int warp_id_vec = threadIdx.x / 64;
      int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec);
      int lane_id = threadIdx.x & 63;
      int row_id = lane_id % 16;
      int col_id = lane_id / 16;

      constexpr int warp_k_num = BLOCK_SIZE_K / WARP_K;
      const int warp_k_id = warp_id % warp_k_num;
      const int warp_n_id = warp_id / warp_k_num;
      constexpr uint32_t static_weight_stride_n = STATIC_N > 0 ? STATIC_N : 0;
      constexpr uint32_t static_output_n = STATIC_OUTPUT_N > 0 ? STATIC_OUTPUT_N : STATIC_N;
      const uint32_t weight_stride_n = static_weight_stride_n > 0 ? static_weight_stride_n : size_n;
      const uint32_t output_logical_n = static_output_n > 0 ? static_output_n : size_n;
      const uint32_t output_stride_n = output_logical_n >> 4;
      const int *sorted_token_ids_offset = sorted_token_ids;
      const uint64_t expert_offset = ((uint64_t)weight_stride_n) * size_kb * expert_id;

      if constexpr (FUSE_NTILE2)
      {
        const int bidy0 = bidy_base * N_LOOP;
        if (bidy0 * BLOCK_SIZE_N * 16 + warp_n_id * 64 * 8 < output_logical_n)
        {
          const bool second_n_valid = (bidy0 + 1) * BLOCK_SIZE_N * 16 + warp_n_id * 64 * 8 < output_logical_n;
          const uint64_t qweight_offset = expert_offset + bidy0 * BLOCK_SIZE_N * 16;
          const uint32_t output_offset0 = bidy0 * BLOCK_SIZE_N;
          const uint32_t output_offset1 = (bidy0 + 1) * BLOCK_SIZE_N;
          const Element *g_qweight = qweight + qweight_offset;
          Element *g_output0 = output + output_offset0;
          Element *g_output1 = output + output_offset1;

          f16_vec<WARP_K / 4, Element> A_reg[WARP_M / mfma_m][2];
          f16_vec<WARP_K / 2, Element> B0_reg[WARP_N / mfma_n][2];
          f16_vec<WARP_K / 2, Element> B1_reg[WARP_N / mfma_n][2];

          floatx4 C0_reg[1][2 * (WARP_M / 16) * (WARP_N / 16)];
          floatx4 C1_reg[1][2 * (WARP_M / 16) * (WARP_N / 16)];
          for (int init = 0; init < (2 * (WARP_M / 16) * (WARP_N / 16)); init++)
          {
            C0_reg[0][init] = {0.0, 0.0, 0.0, 0.0};
            C1_reg[0][init] = {0.0, 0.0, 0.0, 0.0};
          }

          MOE_W16A16_MARLIN_HIP_NN_DECODE_UP_kpack2_ntile2_kernel<WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, WARP_M, WARP_N, WARP_K, Element, STATIC_K, STATIC_N, STATIC_LOOP_K, CACHE_MODE>(input, g_qweight, size_m, A_reg, B0_reg, B1_reg, C0_reg, C1_reg, warp_id, size_k, weight_stride_n, sorted_token_ids_offset, sorted_token_lens, bidx, second_n_valid);

          if (warp_k_id == 0)
          {
            using vec_bf16_2 = __attribute__((__vector_size__(2 * sizeof(uint16_t)))) uint16_t;
            using vec_bf16_8 = __attribute__((__vector_size__(8 * sizeof(uint16_t)))) uint16_t;
            for (int m_tile = 0; m_tile < WARP_M / mfma_m; m_tile++)
            {
              int sorted_token_id = sorted_token_ids_offset[std::min(bidx * BLOCK_SIZE_M + m_tile * mfma_m + row_id, int(sorted_token_lens - 1))];
              int token_index = w16a16_ck_token_id(sorted_token_id);
              if (w16a16_ck_valid_up(sorted_token_id, size_m, 1))
              {
                for (int i = 0; i < 4; i++)
                {
                  vec_bf16_2 D0;
                  vec_bf16_2 D1;
#pragma unroll
                  for (int j = 0; j < 2; j++)
                  {
                    (reinterpret_cast<uint16_t *>(&D0))[j] = w16_f32_to_f16<Element>((C0_reg[0][m_tile * 2 + j])[i]);
                    (reinterpret_cast<uint16_t *>(&D1))[j] = w16_f32_to_f16<Element>((C1_reg[0][m_tile * 2 + j])[i]);
                  }
                  const int gather_base_lane = row_id;
                  uint32_t packed0 = *reinterpret_cast<uint32_t *>(&D0);
                  vec_bf16_8 D0x4;
                  reinterpret_cast<uint32_t *>(&D0x4)[0] = __builtin_amdgcn_ds_bpermute((gather_base_lane + 0 * 16) * 4, packed0);
                  reinterpret_cast<uint32_t *>(&D0x4)[1] = __builtin_amdgcn_ds_bpermute((gather_base_lane + 1 * 16) * 4, packed0);
                  reinterpret_cast<uint32_t *>(&D0x4)[2] = __builtin_amdgcn_ds_bpermute((gather_base_lane + 2 * 16) * 4, packed0);
                  reinterpret_cast<uint32_t *>(&D0x4)[3] = __builtin_amdgcn_ds_bpermute((gather_base_lane + 3 * 16) * 4, packed0);
                  if (col_id == 0)
                  {
                    *reinterpret_cast<vec_bf16_8 *>(&g_output0[token_index * output_stride_n + warp_n_id * WARP_N * 2 + i * 8]) = D0x4;
                  }
                  if (second_n_valid)
                  {
                    uint32_t packed1 = *reinterpret_cast<uint32_t *>(&D1);
                    vec_bf16_8 D1x4;
                    reinterpret_cast<uint32_t *>(&D1x4)[0] = __builtin_amdgcn_ds_bpermute((gather_base_lane + 0 * 16) * 4, packed1);
                    reinterpret_cast<uint32_t *>(&D1x4)[1] = __builtin_amdgcn_ds_bpermute((gather_base_lane + 1 * 16) * 4, packed1);
                    reinterpret_cast<uint32_t *>(&D1x4)[2] = __builtin_amdgcn_ds_bpermute((gather_base_lane + 2 * 16) * 4, packed1);
                    reinterpret_cast<uint32_t *>(&D1x4)[3] = __builtin_amdgcn_ds_bpermute((gather_base_lane + 3 * 16) * 4, packed1);
                    if (col_id == 0)
                    {
                      *reinterpret_cast<vec_bf16_8 *>(&g_output1[token_index * output_stride_n + warp_n_id * WARP_N * 2 + i * 8]) = D1x4;
                    }
                  }
                }
              }
            }
          }
        }
        return;
      }

#pragma unroll
      for (int n_loop = 0; n_loop < N_LOOP; n_loop++)
      {
        const int bidy = bidy_base * N_LOOP + n_loop;
        if (bidy * BLOCK_SIZE_N * 16 + warp_n_id * 64 * 8 >= output_logical_n)
          continue;

        const uint64_t qweight_offset = expert_offset + bidy * BLOCK_SIZE_N * 16;
        const uint32_t output_offset = bidy * BLOCK_SIZE_N;
        const Element *g_qweight = qweight + qweight_offset;
        Element *g_output = output + output_offset;

        f16_vec<WARP_K / 4, Element> A_reg[WARP_M / mfma_m][2];
        f16_vec<WARP_K / 2, Element> B_reg[WARP_N / mfma_n][2];

        floatx4 C_reg[1][2 * (WARP_M / 16) * (WARP_N / 16)];
        for (int init = 0; init < (2 * (WARP_M / 16) * (WARP_N / 16)); init++)
        {
          C_reg[0][init] = {0.0, 0.0, 0.0, 0.0};
        }

        MOE_W16A16_MARLIN_HIP_NN_DECODE_UP_kpack2_kernel<false, WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, WARP_M, WARP_N, WARP_K, STAGES, Element, true, STATIC_K, STATIC_N, STATIC_LOOP_K, CACHE_MODE>(input, g_qweight, size_m, A_reg, B_reg, C_reg, warp_id, size_k, weight_stride_n, 1, sorted_token_ids_offset, sorted_token_lens, expert_id, bidx, bidy);

        if (warp_k_id == 0)
        {
          using vec_bf16_2 = __attribute__((__vector_size__(2 * sizeof(uint16_t)))) uint16_t;
          for (int m_tile = 0; m_tile < WARP_M / mfma_m; m_tile++)
          {
            int sorted_token_id = sorted_token_ids_offset[std::min(bidx * BLOCK_SIZE_M + m_tile * mfma_m + row_id, int(sorted_token_lens - 1))];
            int token_index = w16a16_ck_token_id(sorted_token_id);
            if (w16a16_ck_valid_up(sorted_token_id, size_m, 1))
            {
              for (int i = 0; i < 4; i++)
              {
                vec_bf16_2 D;
#pragma unroll
                for (int j = 0; j < 2; j++)
                {
                  (reinterpret_cast<uint16_t *>(&D))[j] = w16_f32_to_f16<Element>((C_reg[0][m_tile * 2 + j])[i]);
                }
                *reinterpret_cast<vec_bf16_2 *>(&g_output[token_index * output_stride_n + warp_n_id * WARP_N * 2 + col_id * 2 + i * 8]) = D;
              }
            }
          }
        }
      }
    }

    template <int BLOCK_SIZE_M, int BLOCK_SIZE_N, int BLOCK_SIZE_K, int WARP_M, int WARP_N, int WARP_K, int splitk, int N_LOOP, int STATIC_K, int STATIC_N, int STATIC_OUTPUT_N, int STATIC_LOOP_K, int CACHE_MODE, bool FUSE_NTILE2, typename T>
    void launch_MOE_W16A16_MARLIN_HIP_NN_DECODE_UP_TOPK1_NLOOP(const GemmParams3<T> &params)
    {
      constexpr int kwarp = BLOCK_SIZE_K / WARP_K;
      constexpr int nwarp = BLOCK_SIZE_N / (WARP_N * 2);
      constexpr int WARP_NUM = kwarp * nwarp;
      const bool mul_topk_weight = false;

      dim3 blockDim, gridDim;
      blockDim.x = WARP_NUM * 64;
      blockDim.y = 1;
      blockDim.z = 1;

      const uint32_t m_blocks = std::min(DIVIDE(params.sorted_token_lens, BLOCK_SIZE_M), params.size_m);
      constexpr uint32_t static_launch_n = STATIC_OUTPUT_N > 0 ? STATIC_OUTPUT_N : STATIC_N;
      const uint32_t launch_n = static_launch_n > 0 ? static_launch_n : params.size_n;
      const uint32_t n_blocks = DIV_ceil(launch_n, 16 * BLOCK_SIZE_N * N_LOOP);
      const uint32_t k_blocks = splitk;
      gridDim.x = k_blocks;
      gridDim.y = n_blocks;
      gridDim.z = m_blocks;

      constexpr int lds_size = (kwarp > 1) ? (kwarp - 1) * nwarp * 33 * 16 * 4 : 0;
      const hipStream_t stream = at::cuda::getCurrentHIPStream();
      MOE_W16A16_MARLIN_HIP_NN_DECODE_UP_TOPK1_NLOOP<T, WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, WARP_M, WARP_N, WARP_K,
                                                     N_LOOP, STATIC_K, STATIC_N, STATIC_OUTPUT_N, STATIC_LOOP_K, CACHE_MODE, FUSE_NTILE2, mul_topk_weight><<<gridDim, blockDim, lds_size, stream>>>(
          params.ptr_A,
          params.ptr_B0,
          params.ptr_C,
          params.topk_weights,
          params.sorted_token_ids,
          params.expert_ids,
          params.num_tokens_post_pad_ptr,
          params.size_m,
          params.size_n,
          params.size_k,
          params.size_kofb,
          params.sorted_token_lens,
          params.top_k,
          params.delta,
          params.expert_num);
      auto err = cudaGetLastError();
      if (err != cudaSuccess)
      {
        printf("CUDA error in gemm1 topk1 nloop: %s\n", cudaGetErrorString(err));
      }
    }

    template <int BLOCK_SIZE_M, int BLOCK_SIZE_N, int BLOCK_SIZE_K, int WARP_M, int WARP_N, int WARP_K, int splitk, typename T, bool USE_BPERMUTE = false>
    void launch_MOE_W16A16_MARLIN_HIP_NN_DECODE_UP(const GemmParams3<T> &params)
    {
      constexpr int kwarp = BLOCK_SIZE_K / WARP_K;       // 1
      constexpr int nwarp = BLOCK_SIZE_N / (WARP_N * 2); // 1
      constexpr int WARP_NUM = kwarp * nwarp;            // 1
      const bool mul_topk_weight = false;

      dim3 blockDim, gridDim;
      blockDim.x = WARP_NUM * 64;
      blockDim.y = 1;
      blockDim.z = 1;

      gridDim.z = std::min(DIVIDE(params.sorted_token_lens, BLOCK_SIZE_M), params.size_m * params.top_k); // m方向
      gridDim.y = DIV_ceil(params.size_n, 16 * BLOCK_SIZE_N);                                             // n方向
      gridDim.x = splitk;                                                                                 // k方向

      constexpr int lds_size = (kwarp > 1) ? (kwarp - 1) * nwarp * (WARP_N / 16) * 33 * 16 * 4 : 0;
      const hipStream_t stream = at::cuda::getCurrentHIPStream();
      MOE_W16A16_MARLIN_HIP_NN_DECODE_UP<T, WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, WARP_M, WARP_N, WARP_K,
                                         mul_topk_weight, USE_BPERMUTE><<<gridDim, blockDim, lds_size, stream>>>(
          params.ptr_A,
          params.ptr_B0,
          params.ptr_C,
          params.topk_weights,
          params.sorted_token_ids,
          params.expert_ids,
          params.num_tokens_post_pad_ptr,
          params.size_m,
          params.size_n,
          params.size_k,
          params.size_kofb,
          params.sorted_token_lens,
          params.top_k,
          params.delta,
          params.expert_num);
      auto err = cudaGetLastError();
      if (err != cudaSuccess)
      {
        printf("CUDA error in gemm1: %s\n", cudaGetErrorString(err));
      }
    }


    /****************************************nt layout launch*************************************************/
    template <int BLOCK_SIZE_M, int BLOCK_SIZE_N, int BLOCK_SIZE_K, int WARP_M, int WARP_N, int WARP_K, typename T>
    void launch_MOE_W16A16_MARLIN_HIP_NT_PREFILL_UP(const GemmParams3<T> &params)
    {

      constexpr int STAGES = BLOCK_SIZE_K / WARP_K; // 1
      constexpr int WARP_NUM = (BLOCK_SIZE_M / WARP_M) * (BLOCK_SIZE_N / WARP_N);
      const bool mul_topk_weight = false;

      dim3 blockDim, gridDim;
      blockDim.x = WARP_NUM * 64;
      blockDim.y = 1;
      blockDim.z = 1;
      constexpr int bytes_per_element = 2;
      const int real_size_n = (params.size_n * params.size_kofb) / params.size_k;
      gridDim.z = DIVIDE(params.sorted_token_lens, BLOCK_SIZE_M); // m方向
      gridDim.y = DIV_ceil(real_size_n, BLOCK_SIZE_N);            // n方向 16大小分块 320/128数量为2余64
      gridDim.x = 1;                                              // k方向

      const int lds_size = std::max(STAGES * (BLOCK_SIZE_M * WARP_K + BLOCK_SIZE_N * WARP_K) * bytes_per_element, (BLOCK_SIZE_M * BLOCK_SIZE_N * bytes_per_element + BLOCK_SIZE_M * (BLOCK_SIZE_M / 2) * 2 * bytes_per_element) /*padding*/);
      const hipStream_t stream = at::cuda::getCurrentHIPStream();

      BOOL_SWITCH(((real_size_n % BLOCK_SIZE_N) != 0), tail_N_process, [&]
                  { MOE_W16A16_MARLIN_HIP_NT_PREFILL_UP<T, WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, WARP_M, WARP_N, WARP_K,
                                                        mul_topk_weight, tail_N_process><<<gridDim, blockDim, lds_size, stream>>>(
                        params.ptr_A,
                        params.ptr_B0,
                        params.ptr_C,
                        params.topk_weights,
                        params.sorted_token_ids,
                        params.expert_ids,
                        params.num_tokens_post_pad_ptr,
                        params.size_m,
                        params.size_n,
                        params.size_k,
                        params.size_kofb,
                        params.sorted_token_lens,
                        params.top_k,
                        params.delta,
                        params.expert_num); });
      auto err = cudaGetLastError();
      if (err != cudaSuccess)
      {
        printf("CUDA error in gemm1: %s\n", cudaGetErrorString(err));
      }
    }



    template <int BLOCK_SIZE_M, int BLOCK_SIZE_N, int BLOCK_SIZE_K, int WARP_M, int WARP_N, int WARP_K, typename T>
    void launch_MOE_W16A16_MARLIN_HIP_NT_PREFILL_DOWN(const GemmParams3<T> &params)
    {

      constexpr int STAGES = BLOCK_SIZE_K / WARP_K;
      constexpr int WARP_NUM = (BLOCK_SIZE_M / WARP_M) * (BLOCK_SIZE_N / WARP_N);
      const bool mul_topk_weight = true;

      dim3 blockDim, gridDim;
      blockDim.x = WARP_NUM * 64;
      blockDim.y = 1;
      blockDim.z = 1;
      constexpr int bytes_per_element = 2;
      const int real_size_n = (params.size_n * params.size_kofb) / params.size_k;
      const int mfma_m = 16;
      const int warps_m_once = (BLOCK_SIZE_M / WARP_M) * mfma_m;

      gridDim.z = DIVIDE(params.sorted_token_lens, BLOCK_SIZE_M); // m方向
      gridDim.y = DIVIDE(real_size_n, BLOCK_SIZE_N);              // n方向 16大小分块 数量为48
      gridDim.x = 1;                                              // k方向
      const int lds_size = std::max(STAGES * (BLOCK_SIZE_M * WARP_K + BLOCK_SIZE_N * WARP_K * (STAGES - 1)) * bytes_per_element, (warps_m_once * BLOCK_SIZE_N * bytes_per_element + warps_m_once * (warps_m_once / 2) * 2 * bytes_per_element) /*padding*/);
      const hipStream_t stream = at::cuda::getCurrentHIPStream();

      BOOL_SWITCH(((params.size_k % WARP_K) != 0), tail_k_process, [&]
                  { MOE_W16A16_MARLIN_HIP_NT_PREFILL_DOWN<T, WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, WARP_M, WARP_N, WARP_K,
                                                          mul_topk_weight, tail_k_process><<<gridDim, blockDim, lds_size, stream>>>(
                        params.ptr_A,
                        params.ptr_B0,
                        params.ptr_C,
                        params.topk_weights,
                        params.sorted_token_ids,
                        params.expert_ids,
                        params.num_tokens_post_pad_ptr,
                        params.size_m,
                        params.size_n,
                        params.size_k,
                        params.size_kofb,
                        params.sorted_token_lens,
                        params.top_k,
                        params.delta); });

      auto err = cudaGetLastError();
      if (err != cudaSuccess)
      {
        printf("CUDA error in gemm1: %s\n", cudaGetErrorString(err));
      }
    }



    /****************************************prefill bypass-LDS/bpermute kernel*************************************************/

    template <
        typename Element,
        int BLOCK_M,
        int BLOCK_N,
        int WARP_M,
        int WARP_N,
        int WARP_K,
        bool IS_DOWN,
        bool DOUBLE_BUF_B,
        bool NT_STORE>
    __attribute__((hcu_co_issue_vgpr_size(256)))
    __global__ void __launch_bounds__((BLOCK_M / WARP_M) * (BLOCK_N / WARP_N) * 64, 1)
    MOE_W16A16_MARLIN_HIP_NT_PREFILL_BYPASS_LDS_BPERM(
        const Element *__restrict__ input,
        const Element *__restrict__ qweight,
        Element *__restrict__ output,
        const float *__restrict__ topk_weights,
        const int32_t *__restrict__ sorted_token_ids,
        const int32_t *__restrict__ expert_ids,
        const int32_t *__restrict__ num_tokens_post_pad,
        uint32_t size_m,
        uint32_t size_n,
        uint32_t size_k,
        uint32_t size_kb,
        uint32_t sorted_token_lens,
        uint32_t top_k,
        uint32_t delta,
        uint32_t expert_num)
    {
      constexpr int WARP_N_NUM = BLOCK_N / WARP_N;
      constexpr int WARP_M_NUM = BLOCK_M / WARP_M;
      constexpr int WARP_NUM = WARP_M_NUM * WARP_N_NUM;
      constexpr int MFMA_M = 16;
      constexpr int MFMA_N = 16;
      constexpr int MFMA_K = 16;
      constexpr int MARLIN_K = 16;
      constexpr int MARLIN_N = 32;
      constexpr int BYTES_PER_ELEM = 2;

      const int bidx = blockIdx.z;
      const int bidy = blockIdx.y;

      if (bidx * BLOCK_M >= num_tokens_post_pad[0])
        return;
      const int first_tok = sorted_token_ids[bidx * BLOCK_M];
      if constexpr (IS_DOWN)
      {
        if (!w16a16_ck_valid_down(first_tok, size_m, top_k))
          return;
      }
      else
      {
        if (!w16a16_ck_valid_up(first_tok, size_m, top_k))
          return;
      }

      const int32_t expert_id = expert_ids[bidx / delta];
      if (expert_id < 0 || static_cast<uint32_t>(expert_id) >= expert_num)
        return;

      const int real_size_n = (size_n * size_kb) / size_k;
      const uint64_t expert_offset = static_cast<uint64_t>(size_n) * size_kb * expert_id;
      const uint64_t qweight_offset = expert_offset + static_cast<uint64_t>(bidy) * (BLOCK_N / MARLIN_N) * (MARLIN_K * MARLIN_N);
      const Element *g_qweight = qweight + qweight_offset;
      Element *g_output = output + bidy * BLOCK_N;

      const int warp_id = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
      const int lane_id = threadIdx.x & 63;
      const int row_id = lane_id & 15;
      const int col_id = lane_id >> 4;
      const int warp_n_id = warp_id % WARP_N_NUM;
      const int warp_m_id = warp_id / WARP_N_NUM;

      extern __shared__ uint8_t smem[];
      Element *A_lds = reinterpret_cast<Element *>(smem);
      constexpr int A_STAGE_ELEMS = BLOCK_M * WARP_K;

      constexpr int VEC_ELEMS = 8;
      constexpr int THREADS_PER_ROW = WARP_K / VEC_ELEMS;
      constexpr int ROWS_PER_WAVE = 64 / THREADS_PER_ROW;
      constexpr int TOTAL_A_WAVES = BLOCK_M / ROWS_PER_WAVE;
      constexpr int A_LOADS_PER_WARP = (TOTAL_A_WAVES + WARP_NUM - 1) / WARP_NUM;

      constexpr int PER_PHASE = (WARP_K == 32) ? 2 : 1;
      constexpr int MAX_PHASE = THREADS_PER_ROW;

      const int lane_m_a = lane_id / THREADS_PER_ROW;
      const int lane_k_a = lane_id & (THREADS_PER_ROW - 1);
      const int seqlen_A_stride = size_k * BYTES_PER_ELEM;

      int precompute_A_gvOffset[A_LOADS_PER_WARP];
      int precompute_A_lds_wr[A_LOADS_PER_WARP];
#pragma unroll
      for (int load = 0; load < A_LOADS_PER_WARP; ++load)
      {
        const int wave_idx = load * WARP_NUM + warp_id;
        if (wave_idx < TOTAL_A_WAVES)
        {
          const int block_row = wave_idx * ROWS_PER_WAVE + lane_m_a;
          const int s_tok = sorted_token_ids[std::min(bidx * BLOCK_M + block_row, static_cast<int>(sorted_token_lens - 1))];
          int g_row;
          if constexpr (IS_DOWN)
          {
            g_row = std::min(w16a16_ck_flat_id(s_tok, top_k), static_cast<int>(size_m - 1));
          }
          else
          {
            g_row = std::min(w16a16_ck_token_id(s_tok), static_cast<int>(size_m - 1));
          }
          const int phase = (block_row / PER_PHASE) & (MAX_PHASE - 1);
          const int col_swiz = lane_k_a ^ phase;
          precompute_A_gvOffset[load] = g_row * seqlen_A_stride + col_swiz * (VEC_ELEMS * BYTES_PER_ELEM);
          precompute_A_lds_wr[load] = wave_idx * 64 * VEC_ELEMS;
        }
        else
        {
          precompute_A_gvOffset[load] = 0;
          precompute_A_lds_wr[load] = 0;
        }
      }

      constexpr int WM_TILES = WARP_M / MFMA_M;
      constexpr int WN_MARLIN = WARP_N / MARLIN_N;
      constexpr int WN_TILES = WARP_N / MFMA_N;
      constexpr int WK_TILES = WARP_K / MFMA_K;

      int precompute_A_lds_rd[WM_TILES][WK_TILES];
#pragma unroll
      for (int mt = 0; mt < WM_TILES; ++mt)
      {
        const int block_row = warp_m_id * WARP_M + mt * MFMA_M + row_id;
        const int phase = (block_row / PER_PHASE) & (MAX_PHASE - 1);
        const int row_base_dw = block_row * (WARP_K / 2);
#pragma unroll
        for (int kt = 0; kt < WK_TILES; ++kt)
        {
          const int col4 = kt * 4 + col_id;
          const int chunk8 = col4 >> 1;
          const int half_in_8 = col4 & 1;
          const int swiz_chunk8 = chunk8 ^ phase;
          precompute_A_lds_rd[mt][kt] = row_base_dw + swiz_chunk8 * 4 + half_in_8 * 2;
        }
      }

      w16_union_vec<Element, 4> A_reg[WM_TILES][WK_TILES];
      constexpr int B_BUFS = DOUBLE_BUF_B ? 2 : 1;
      w16_union_vec<Element, 8> B_reg[B_BUFS][WN_MARLIN][WK_TILES];
      floatx4 C_reg[WM_TILES * WN_TILES];
#pragma unroll
      for (int i = 0; i < WM_TILES * WN_TILES; ++i)
      {
        C_reg[i] = {0.0f, 0.0f, 0.0f, 0.0f};
      }

      auto load_A_stage = [&](int k_step, auto stage_c)
      {
        constexpr int stage = decltype(stage_c)::value;
        const int gsOffset = k_step * WARP_K * BYTES_PER_ELEM;
        constexpr int stage_lds_base = stage * A_STAGE_ELEMS;
#pragma unroll
        for (int load = 0; load < A_LOADS_PER_WARP; ++load)
        {
          if (load * WARP_NUM + warp_id < TOTAL_A_WAVES)
          {
            buffer_load_lds_dwordx4(
                input, A_lds,
                stage_lds_base + precompute_A_lds_wr[load],
                precompute_A_gvOffset[load],
                gsOffset);
          }
        }
      };

      const Element *B_warp_base = g_qweight + warp_n_id * WN_MARLIN * 512 + lane_id * 8;
      const int k_stride_B = WK_TILES * size_n;

      auto load_B_stage = [&](int k_step, auto buf_c)
      {
        constexpr int buf_idx = DOUBLE_BUF_B ? decltype(buf_c)::value : 0;
        const Element *B_ptr = B_warp_base + static_cast<uint64_t>(k_step) * k_stride_B;
#pragma unroll
        for (int nt = 0; nt < WN_MARLIN; ++nt)
        {
#pragma unroll
          for (int kt = 0; kt < WK_TILES; ++kt)
          {
            B_reg[buf_idx][nt][kt].int4_array[0] =
                *reinterpret_cast<const intx4 *>(B_ptr + nt * 512 + kt * size_n);
          }
        }
      };

      using v4elem_t = typename w16_vec<Element, 4>::type;
      v4elem_t *A_lds_v4 = reinterpret_cast<v4elem_t *>(A_lds);

      auto read_A_lds = [&](auto stage_c)
      {
        constexpr int stage = decltype(stage_c)::value;
        constexpr int stage_dw_off = stage * (A_STAGE_ELEMS / 2);
#pragma unroll
        for (int kt = 0; kt < WK_TILES; ++kt)
        {
#pragma unroll
          for (int mt = 0; mt < WM_TILES; ++mt)
          {
            w16_inline_ds_read2_b32_no_wait(
                A_lds_v4,
                precompute_A_lds_rd[mt][kt] + stage_dw_off,
                A_reg[mt][kt].int2_array[0],
                1);
          }
        }
      };

      auto compute_mfma = [&](auto buf_c)
      {
        constexpr int buf_idx = DOUBLE_BUF_B ? decltype(buf_c)::value : 0;
#pragma unroll
        for (int kt = 0; kt < WK_TILES; ++kt)
        {
#pragma unroll
          for (int mt = 0; mt < WM_TILES; ++mt)
          {
#pragma unroll
            for (int nt = 0; nt < WN_MARLIN; ++nt)
            {
#pragma unroll
              for (int sub = 0; sub < 2; ++sub)
              {
                const int c_idx = mt * WN_TILES + nt * 2 + sub;
                C_reg[c_idx] = mmac<Element>(
                    *reinterpret_cast<const v4elem_t *>(&A_reg[mt][kt].scalar_array[0]),
                    *reinterpret_cast<const v4elem_t *>(&B_reg[buf_idx][nt][kt].int2_array[sub]),
                    C_reg[c_idx]);
              }
            }
          }
        }
      };

      using C0 = std::integral_constant<int, 0>;
      using C1 = std::integral_constant<int, 1>;
      const int num_k_steps = size_k / WARP_K;

      if constexpr (DOUBLE_BUF_B)
      {
        load_A_stage(0, C0{});
        load_B_stage(0, C0{});
        vmcnt_wait(0);
        read_A_lds(C0{});
        lgkmcnt_wait(0);

        for (int k = 0; k < num_k_steps - 2; k += 2)
        {
          load_A_stage(k + 1, C1{});
          load_B_stage(k + 1, C1{});
          compute_mfma(C0{});
          vmcnt_wait(0);
          read_A_lds(C1{});
          lgkmcnt_wait(0);

          load_A_stage(k + 2, C0{});
          load_B_stage(k + 2, C0{});
          compute_mfma(C1{});
          vmcnt_wait(0);
          read_A_lds(C0{});
          lgkmcnt_wait(0);
        }

        load_A_stage(num_k_steps - 1, C1{});
        load_B_stage(num_k_steps - 1, C1{});
        compute_mfma(C0{});
        vmcnt_wait(0);
        read_A_lds(C1{});
        lgkmcnt_wait(0);
        compute_mfma(C1{});
      }
      else
      {
        load_A_stage(0, C0{});
        vmcnt_wait(0);

        for (int k = 0; k < num_k_steps - 2; k += 2)
        {
          load_A_stage(k + 1, C1{});
          load_B_stage(k, C0{});
          read_A_lds(C0{});
          lgkmcnt_wait(0);
          compute_mfma(C0{});
          vmcnt_wait(0);

          load_A_stage(k + 2, C0{});
          load_B_stage(k + 1, C0{});
          read_A_lds(C1{});
          lgkmcnt_wait(0);
          compute_mfma(C0{});
          vmcnt_wait(0);
        }

        load_A_stage(num_k_steps - 1, C1{});
        load_B_stage(num_k_steps - 2, C0{});
        read_A_lds(C0{});
        lgkmcnt_wait(0);
        compute_mfma(C0{});
        vmcnt_wait(0);

        load_B_stage(num_k_steps - 1, C0{});
        read_A_lds(C1{});
        lgkmcnt_wait(0);
        compute_mfma(C0{});
      }

      using vec_u32_4 = __attribute__((__vector_size__(4 * sizeof(uint32_t)))) uint32_t;
      const int n_col_base = warp_n_id * WARP_N + col_id * 8;

#pragma unroll
      for (int mt = 0; mt < WM_TILES; ++mt)
      {
        const int block_row = warp_m_id * WARP_M + mt * MFMA_M + row_id;
        const int s_tok = sorted_token_ids[std::min(bidx * BLOCK_M + block_row, static_cast<int>(sorted_token_lens - 1))];
        const int flat_id = w16a16_ck_flat_id(s_tok, top_k);
        const bool valid_row = IS_DOWN ? w16a16_ck_valid_down(s_tok, size_m, top_k) : w16a16_ck_valid_up(s_tok, size_m, top_k);
        float w_val = 1.0f;
        if constexpr (IS_DOWN)
        {
          w_val = valid_row ? topk_weights[std::min(flat_id, static_cast<int>(size_m - 1))] : 0.0f;
        }
        Element *row_out_ptr = g_output + static_cast<uint64_t>(flat_id) * real_size_n;

#pragma unroll
        for (int nt = 0; nt < WN_MARLIN; ++nt)
        {
          const floatx4 c0 = C_reg[mt * WN_TILES + nt * 2 + 0];
          const floatx4 c1 = C_reg[mt * WN_TILES + nt * 2 + 1];

          vec_u32_4 out_vec;
#pragma unroll
          for (int r = 0; r < 4; ++r)
          {
            float v0 = c0[r];
            float v1 = c1[r];
            if constexpr (IS_DOWN)
            {
              v0 *= w_val;
              v1 *= w_val;
            }
            const uint32_t packed =
                (static_cast<uint32_t>(w16_f32_to_f16<Element>(v1)) << 16) |
                static_cast<uint32_t>(w16_f32_to_f16<Element>(v0));
            const uint32_t g0 = __builtin_amdgcn_ds_bpermute((row_id + 0) << 2, packed);
            const uint32_t g1 = __builtin_amdgcn_ds_bpermute((row_id + 16) << 2, packed);
            const uint32_t g2 = __builtin_amdgcn_ds_bpermute((row_id + 32) << 2, packed);
            const uint32_t g3 = __builtin_amdgcn_ds_bpermute((row_id + 48) << 2, packed);
            if (col_id == r)
            {
              out_vec[0] = g0;
              out_vec[1] = g1;
              out_vec[2] = g2;
              out_vec[3] = g3;
            }
          }

          const int col_n = n_col_base + nt * MARLIN_N;
          if (valid_row && (bidy * BLOCK_N + col_n < real_size_n))
          {
            vec_u32_4 *dst = reinterpret_cast<vec_u32_4 *>(row_out_ptr + col_n);
            if constexpr (NT_STORE)
            {
              __builtin_nontemporal_store(out_vec, dst);
            }
            else
            {
              *dst = out_vec;
            }
          }
        }
      }
    }

    template <int BLOCK_SIZE_M, int BLOCK_SIZE_N, int WARP_M, int WARP_N, int WARP_K, bool IS_DOWN, bool DOUBLE_BUF_B, bool NT_STORE, typename T>
    void launch_MOE_W16A16_MARLIN_HIP_NT_PREFILL_BYPASS_LDS_BPERM(const GemmParams3<T> &params)
    {
      constexpr int WARP_NUM = (BLOCK_SIZE_M / WARP_M) * (BLOCK_SIZE_N / WARP_N);
      const int real_size_n = (params.size_n * params.size_kofb) / params.size_k;
      const int lds_size = 2 * BLOCK_SIZE_M * WARP_K * 2;

      dim3 blockDim(WARP_NUM * 64, 1, 1);
      dim3 gridDim(1, DIV_ceil(real_size_n, BLOCK_SIZE_N), DIVIDE(params.sorted_token_lens, BLOCK_SIZE_M));

      const hipStream_t stream = at::cuda::getCurrentHIPStream();
      MOE_W16A16_MARLIN_HIP_NT_PREFILL_BYPASS_LDS_BPERM<T, BLOCK_SIZE_M, BLOCK_SIZE_N, WARP_M, WARP_N, WARP_K, IS_DOWN, DOUBLE_BUF_B, NT_STORE><<<gridDim, blockDim, lds_size, stream>>>(
          params.ptr_A,
          params.ptr_B0,
          params.ptr_C,
          params.topk_weights,
          params.sorted_token_ids,
          params.expert_ids,
          params.num_tokens_post_pad_ptr,
          params.size_m,
          params.size_n,
          params.size_k,
          params.size_kofb,
          params.sorted_token_lens,
          params.top_k,
          params.delta,
          params.expert_num);

      auto err = cudaGetLastError();
      if (err != cudaSuccess)
      {
        printf("CUDA error in prefill_bypass_lds_bperm: %s\n", cudaGetErrorString(err));
      }
    }

  } // namespace native
} // namespace at
