// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <ATen/ATen.h>
#include <ATen/cuda/Atomic.cuh>
#include <hipcub/hipcub.hpp>

#include "compat.h"
#include "dispatch_utils.h"

#define CEILDIV(x, y) (((x) + (y) - 1) / (y))
#ifndef WARP_SIZE
#define WARP_SIZE 64
#endif

namespace moe_c
{

  namespace
  {
    __device__ __forceinline__ int32_t index(int32_t total_col, int32_t row,
                                             int32_t col)
    {
      // don't worry about overflow because num_experts is relatively small
      return row * total_col + col;
    }

    inline uint32_t next_pow2(uint32_t x) noexcept
    {
      --x;
      x |= x >> 1;
      x |= x >> 2;
      x |= x >> 4;
      x |= x >> 8;
      x |= x >> 16;
      return x + 1;
    }
  } // namespace

  template <typename scalar_t, typename token_cnts_t>
  __global__ void moe_align_block_size_kernel(scalar_t *__restrict__ topk_ids,
                                              int32_t *sorted_token_ids,
                                              int32_t *expert_ids,
                                              int32_t *total_tokens_post_pad,
                                              int32_t num_experts,
                                              int32_t block_size, size_t numel)
  {
    const size_t tokens_per_thread = CEILDIV(numel, blockDim.x);
    const size_t start_idx = threadIdx.x * tokens_per_thread;

    extern __shared__ int32_t shared_mem[];
    int32_t *cumsum = shared_mem; // 1d tensor with shape (num_experts + 1)
    token_cnts_t *tokens_cnts =
        (token_cnts_t *)(shared_mem + num_experts +
                         1); // 2d tensor with shape (blockDim.x + 1, num_experts)

    for (int i = 0; i < num_experts; ++i)
    {
      tokens_cnts[index(num_experts, threadIdx.x + 1, i)] = 0;
    }

    /**
     * In the first step we compute token_cnts[thread_index + 1][expert_index],
     * which counts how many tokens in the token shard of thread_index are
     * assigned to expert expert_index.
     */
    for (int i = start_idx; i < numel && i < start_idx + tokens_per_thread; ++i)
    {
      int res = topk_ids[i];
      if (res == -1)
      {
      }
      else
      {
        ++tokens_cnts[index(num_experts, threadIdx.x + 1, res)];
      }
    }

    __syncthreads();

    // For each expert we accumulate the token counts from the different threads.
    if (threadIdx.x < num_experts)
    {
      tokens_cnts[index(num_experts, 0, threadIdx.x)] = 0;
      for (int i = 1; i <= blockDim.x; ++i)
      {
        tokens_cnts[index(num_experts, i, threadIdx.x)] +=
            tokens_cnts[index(num_experts, i - 1, threadIdx.x)];
      }
    }

    __syncthreads();

    // We accumulate the token counts of all experts in thread 0.
    if (threadIdx.x == 0)
    {
      cumsum[0] = 0;
      for (int i = 1; i <= num_experts; ++i)
      {
        cumsum[i] = cumsum[i - 1] +
                    CEILDIV(tokens_cnts[index(num_experts, blockDim.x, i - 1)],
                            block_size) *
                        block_size;
      }
      *total_tokens_post_pad = static_cast<int32_t>(cumsum[num_experts]);
    }

    __syncthreads();

    const int32_t total_padded = cumsum[num_experts];
    const int32_t valid_m_blocks = CEILDIV(total_padded, block_size);
    const int32_t max_m_blocks = CEILDIV(
        static_cast<int32_t>(numel) + num_experts * (block_size - 1),
        block_size);
    for (int32_t i = valid_m_blocks + threadIdx.x; i < max_m_blocks;
         i += blockDim.x)
    {
      expert_ids[i] = 0;
    }

    /**
     * For each expert, each thread processes the tokens of the corresponding
     * blocks and stores the corresponding expert_id for each block.
     */
    if (threadIdx.x < num_experts)
    {
      const int32_t expert_begin = cumsum[threadIdx.x];
      const int32_t expert_end = cumsum[threadIdx.x + 1];
      for (int i = cumsum[threadIdx.x]; i < cumsum[threadIdx.x + 1];
           i += block_size)
      {
        expert_ids[i / block_size] = threadIdx.x;
      }

      const int32_t raw_count = static_cast<int32_t>(
          tokens_cnts[index(num_experts, blockDim.x, threadIdx.x)]);
      for (int32_t i = expert_begin + raw_count; i < expert_end; ++i)
      {
        sorted_token_ids[i] = static_cast<int32_t>(numel);
      }
    }

    /**
     * Each thread processes a token shard, calculating the index of each token
     * after sorting by expert number. Given the example topk_ids =
     * [0,1,2,1,2,3,0,3,4] and block_size = 4, then the output would be [0, 6, *,
     * *, 1, 3, *, *, 2, 4, *, *, 5, 7, *, *, 8, *, *, *], where * represents a
     * padding value.
     */
    for (int i = start_idx; i < numel && i < start_idx + tokens_per_thread; ++i)
    {
      int res2 = topk_ids[i];
      if (res2 == -1)
      {
      }
      else
      {
        int32_t expert_id = res2;
        /** The cumsum[expert_id] stores the starting index of the tokens that the
         * expert with expert_id needs to process, and
         * tokens_cnts[threadIdx.x][expert_id] stores the indices of the tokens
         * processed by the expert with expert_id within the current thread's token
         * shard.
         */
        int32_t rank_post_pad =
            tokens_cnts[index(num_experts, threadIdx.x, expert_id)] +
            cumsum[expert_id];
        sorted_token_ids[rank_post_pad] = i;
        ++tokens_cnts[index(num_experts, threadIdx.x, expert_id)];
      }
    }
  }

  // Global-memory fallback migrated to the current SGLang two-kernel
  // algorithm. The token order within the same expert is atomic-order based.
  template <typename scalar_t>
  __global__ void moe_align_block_size_global_mem_kernel(
      scalar_t *__restrict__ topk_ids, int32_t *sorted_token_ids,
      int32_t *expert_ids, int32_t *total_tokens_post_pad, int32_t num_experts,
      int32_t block_size, size_t numel, int32_t *cumsum,
      bool pad_sorted_token_ids, int32_t scan_size,
      int32_t max_num_tokens_padded)
  {
    constexpr int kVecSize = 4;
    using Vec = int4;

    if (blockIdx.x == 1)
    {
      if (pad_sorted_token_ids)
      {
        Vec fill_vec;
        fill_vec.x = fill_vec.y = fill_vec.z = fill_vec.w =
            static_cast<int32_t>(numel);
        int32_t total_vecs = (max_num_tokens_padded + kVecSize - 1) / kVecSize;
        Vec *out_ptr = reinterpret_cast<Vec *>(sorted_token_ids);
        for (int32_t i = threadIdx.x; i < total_vecs; i += blockDim.x)
        {
          out_ptr[i] = fill_vec;
        }
      }
      return;
    }

    extern __shared__ int32_t smem[];
    int32_t *shared_counts = smem;
    int32_t *prefix = shared_counts + num_experts;
    int32_t *scan_buf = prefix + num_experts + 1;
    __shared__ int32_t s_total_tokens_post_pad;

    const size_t tid = threadIdx.x;
    const size_t stride = blockDim.x;

    for (int32_t i = tid; i < num_experts; i += stride)
    {
      shared_counts[i] = 0;
    }
    __syncthreads();

    for (size_t i = tid; i < numel; i += stride)
    {
      int32_t expert_id = static_cast<int32_t>(topk_ids[i]);
      if (expert_id >= 0 && expert_id < num_experts)
      {
        atomicAdd(&shared_counts[expert_id], 1);
      }
    }
    __syncthreads();

    if (tid < num_experts)
    {
      int32_t count = shared_counts[tid];
      scan_buf[tid] = CEILDIV(count, block_size) * block_size;
    }
    if (tid >= num_experts && tid < scan_size)
    {
      scan_buf[tid] = 0;
    }
    __syncthreads();

    int offset = 1;
#pragma unroll
    for (int d = scan_size >> 1; d > 0; d >>= 1)
    {
      if (tid < d)
      {
        int ai = offset * (2 * tid + 1) - 1;
        int bi = offset * (2 * tid + 2) - 1;
        scan_buf[bi] += scan_buf[ai];
      }
      offset <<= 1;
      __syncthreads();
    }

    if (tid == 0)
    {
      prefix[num_experts] = scan_buf[scan_size - 1];
      scan_buf[scan_size - 1] = 0;
    }
    __syncthreads();

#pragma unroll
    for (int d = 1; d < scan_size; d <<= 1)
    {
      offset >>= 1;
      if (tid < d)
      {
        int ai = offset * (2 * tid + 1) - 1;
        int bi = offset * (2 * tid + 2) - 1;
        if (bi < scan_size)
        {
          int temp = scan_buf[ai];
          scan_buf[ai] = scan_buf[bi];
          scan_buf[bi] += temp;
        }
      }
      __syncthreads();
    }

    for (int32_t i = tid; i < num_experts; i += stride)
    {
      prefix[i] = scan_buf[i];
    }
    if (tid == 0)
    {
      s_total_tokens_post_pad = prefix[num_experts];
      *total_tokens_post_pad = s_total_tokens_post_pad;
    }
    __syncthreads();

    for (int32_t i = tid; i <= num_experts; i += stride)
    {
      cumsum[i] = prefix[i];
    }

    const int32_t num_blocks = s_total_tokens_post_pad / block_size;
    const int32_t max_m_blocks = CEILDIV(max_num_tokens_padded, block_size);
    for (int32_t i = num_blocks + tid; i < max_m_blocks; i += stride)
    {
      expert_ids[i] = 0;
    }

    for (int32_t i = tid; i < num_blocks; i += stride)
    {
      int32_t block_start = i * block_size;
      int32_t left = 0;
      int32_t right = num_experts;
      while (left < right)
      {
        int32_t mid = (left + right) >> 1;
        if (prefix[mid] <= block_start)
        {
          left = mid + 1;
        }
        else
        {
          right = mid;
        }
      }
      expert_ids[i] = left - 1;
    }
  }

  template <typename scalar_t, int EXPERTS_PER_THREAD>
  __global__ void moe_align_block_size_global_mem_kernel_v2(
      scalar_t *__restrict__ topk_ids, int32_t *sorted_token_ids,
      int32_t *expert_ids, int32_t *total_tokens_post_pad, int32_t num_experts,
      int32_t padded_num_experts, int32_t block_size, size_t numel,
      int32_t *cumsum, bool pad_sorted_token_ids,
      int32_t max_num_tokens_padded)
  {
    constexpr int kVecSize = 4;
    using Vec = int4;

    if (blockIdx.x == 1)
    {
      if (pad_sorted_token_ids)
      {
        Vec fill_vec;
        fill_vec.x = fill_vec.y = fill_vec.z = fill_vec.w =
            static_cast<int32_t>(numel);
        int32_t total_vecs = (max_num_tokens_padded + kVecSize - 1) / kVecSize;
        Vec *out_ptr = reinterpret_cast<Vec *>(sorted_token_ids);
        for (int32_t i = threadIdx.x; i < total_vecs; i += blockDim.x)
        {
          out_ptr[i] = fill_vec;
        }
      }
      return;
    }

    extern __shared__ int32_t smem[];
    int32_t *shared_counts = smem;
    int32_t *warp_sums = smem + padded_num_experts;

    const size_t tid = threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid & (WARP_SIZE - 1);

    for (int32_t i = tid; i < padded_num_experts; i += blockDim.x)
    {
      shared_counts[i] = 0;
    }
    __syncthreads();

    for (size_t i = tid; i < numel; i += blockDim.x)
    {
      int32_t expert_id = static_cast<int32_t>(topk_ids[i]);
      if (expert_id >= 0 && expert_id < num_experts)
      {
        atomicAdd(&shared_counts[expert_id], 1);
      }
    }
    __syncthreads();

    const int my_start = tid * EXPERTS_PER_THREAD;
    int32_t local_padded[EXPERTS_PER_THREAD];
    int32_t thread_sum = 0;
#pragma unroll
    for (int i = 0; i < EXPERTS_PER_THREAD; ++i)
    {
      int eid = my_start + i;
      if (eid < num_experts)
      {
        local_padded[i] = CEILDIV(shared_counts[eid], block_size) * block_size;
      }
      else
      {
        local_padded[i] = 0;
      }
      thread_sum += local_padded[i];
    }

    int32_t warp_prefix = thread_sum;
#pragma unroll
    for (int offset = 1; offset < WARP_SIZE; offset <<= 1)
    {
      int32_t n = __shfl_up(warp_prefix, offset, WARP_SIZE);
      if (lane_id >= offset)
      {
        warp_prefix += n;
      }
    }
    int32_t warp_total = warp_prefix;
    warp_prefix -= thread_sum;
    if (lane_id == WARP_SIZE - 1)
    {
      warp_sums[warp_id] = warp_total;
    }
    __syncthreads();

    const int num_warps = (blockDim.x + WARP_SIZE - 1) / WARP_SIZE;
    if (tid < WARP_SIZE)
    {
      int32_t val = (tid < num_warps) ? warp_sums[tid] : 0;
      int32_t incl = val;
#pragma unroll
      for (int offset = 1; offset < WARP_SIZE; offset <<= 1)
      {
        int32_t n = __shfl_up(incl, offset, WARP_SIZE);
        if (lane_id >= offset)
        {
          incl += n;
        }
      }
      warp_sums[tid] = incl - val;
    }
    __syncthreads();

    int32_t thread_prefix = warp_sums[warp_id] + warp_prefix;
    int32_t running = 0;
#pragma unroll
    for (int i = 0; i < EXPERTS_PER_THREAD; ++i)
    {
      int eid = my_start + i;
      if (eid < num_experts)
      {
        cumsum[eid] = thread_prefix + running;
      }
      running += local_padded[i];
    }

    if (tid == blockDim.x - 1)
    {
      cumsum[num_experts] = thread_prefix + thread_sum;
      *total_tokens_post_pad = thread_prefix + thread_sum;
    }
    __syncthreads();

    const int32_t total_padded = cumsum[num_experts];
    const int32_t valid_m_blocks = CEILDIV(total_padded, block_size);
    const int32_t max_m_blocks = CEILDIV(max_num_tokens_padded, block_size);
    for (int32_t i = valid_m_blocks + tid; i < max_m_blocks; i += blockDim.x)
    {
      expert_ids[i] = 0;
    }

#pragma unroll
    for (int i = 0; i < EXPERTS_PER_THREAD; ++i)
    {
      int eid = my_start + i;
      if (eid < num_experts)
      {
        for (int j = cumsum[eid]; j < cumsum[eid + 1]; j += block_size)
        {
          expert_ids[j / block_size] = eid;
        }
      }
    }
  }

  // Adapted from current SGLang moe_align_kernel.cu, but keeps AITER native
  // expert id semantics: valid experts are [0, num_experts), and -1 is skipped.
  template <typename scalar_t>
  __global__ void sgl_moe_align_block_size_kernel(
      scalar_t *__restrict__ topk_ids, int32_t *sorted_token_ids,
      int32_t *expert_ids, int32_t *total_tokens_post_pad, int32_t num_experts,
      int32_t block_size, size_t numel, int32_t *cumsum,
      bool pad_sorted_token_ids, int32_t scan_size,
      int32_t max_num_tokens_padded)
  {
    constexpr int kVecSize = 4;
    using Vec = int4;

    if (blockIdx.x == 1)
    {
      if (pad_sorted_token_ids)
      {
        Vec fill_vec;
        fill_vec.x = fill_vec.y = fill_vec.z = fill_vec.w =
            static_cast<int32_t>(numel);
        int32_t total_vecs = (max_num_tokens_padded + kVecSize - 1) / kVecSize;
        Vec *out_ptr = reinterpret_cast<Vec *>(sorted_token_ids);
        for (int32_t i = threadIdx.x; i < total_vecs; i += blockDim.x)
        {
          out_ptr[i] = fill_vec;
        }
      }
      return;
    }

    extern __shared__ int32_t smem[];
    int32_t *shared_counts = smem;
    int32_t *prefix = shared_counts + num_experts;
    int32_t *scan_buf = prefix + num_experts + 1;
    __shared__ int32_t s_total_tokens_post_pad;

    const size_t tid = threadIdx.x;
    const size_t stride = blockDim.x;

    for (int32_t i = tid; i < num_experts; i += stride)
    {
      shared_counts[i] = 0;
    }
    __syncthreads();

    for (size_t i = tid; i < numel; i += stride)
    {
      int32_t expert_id = static_cast<int32_t>(topk_ids[i]);
      if (expert_id >= 0 && expert_id < num_experts)
      {
        atomicAdd(&shared_counts[expert_id], 1);
      }
    }
    __syncthreads();

    if (tid < num_experts)
    {
      int32_t count = shared_counts[tid];
      scan_buf[tid] = CEILDIV(count, block_size) * block_size;
    }
    if (tid >= num_experts && tid < scan_size)
    {
      scan_buf[tid] = 0;
    }
    __syncthreads();

    int offset = 1;
#pragma unroll
    for (int d = scan_size >> 1; d > 0; d >>= 1)
    {
      if (tid < d)
      {
        int ai = offset * (2 * tid + 1) - 1;
        int bi = offset * (2 * tid + 2) - 1;
        scan_buf[bi] += scan_buf[ai];
      }
      offset <<= 1;
      __syncthreads();
    }

    if (tid == 0)
    {
      prefix[num_experts] = scan_buf[scan_size - 1];
      scan_buf[scan_size - 1] = 0;
    }
    __syncthreads();

#pragma unroll
    for (int d = 1; d < scan_size; d <<= 1)
    {
      offset >>= 1;
      if (tid < d)
      {
        int ai = offset * (2 * tid + 1) - 1;
        int bi = offset * (2 * tid + 2) - 1;
        if (bi < scan_size)
        {
          int temp = scan_buf[ai];
          scan_buf[ai] = scan_buf[bi];
          scan_buf[bi] += temp;
        }
      }
      __syncthreads();
    }

    for (int32_t i = tid; i < num_experts; i += stride)
    {
      prefix[i] = scan_buf[i];
    }
    if (tid == 0)
    {
      s_total_tokens_post_pad = prefix[num_experts];
      *total_tokens_post_pad = s_total_tokens_post_pad;
    }
    __syncthreads();

    for (int32_t i = tid; i <= num_experts; i += stride)
    {
      cumsum[i] = prefix[i];
    }

    const int32_t num_blocks = s_total_tokens_post_pad / block_size;
    const int32_t max_m_blocks = CEILDIV(max_num_tokens_padded, block_size);
    for (int32_t i = num_blocks + tid; i < max_m_blocks; i += stride)
    {
      expert_ids[i] = 0;
    }

    for (int32_t i = tid; i < num_blocks; i += stride)
    {
      int32_t block_start = i * block_size;
      int32_t left = 0;
      int32_t right = num_experts;
      while (left < right)
      {
        int32_t mid = (left + right) >> 1;
        if (prefix[mid] <= block_start)
        {
          left = mid + 1;
        }
        else
        {
          right = mid;
        }
      }
      expert_ids[i] = left - 1;
    }
  }

  // Last-block part of the multi-block sgl align: padded exclusive scan of counts (block_size
  // padding per expert) into sh[0..num_experts] and seg_start, num_tokens_post_pad and expert_ids.
  // 256 threads, num_experts <= 1024.
  __device__ __forceinline__ void sgl_moe_align_padded_scan(const int32_t *__restrict__ counts, int32_t *sh,
                                                            int32_t *wsum, int32_t *__restrict__ seg_start,
                                                            int32_t *__restrict__ expert_ids,
                                                            int32_t *__restrict__ total_tokens_post_pad,
                                                            int32_t num_experts, int32_t block_size,
                                                            int32_t max_num_tokens_padded)
  {
    constexpr int NT = 256;
    constexpr int PER = 4; // experts per thread: num_experts <= NT * PER
    const int tid = threadIdx.x;
    int v[PER], local = 0;
#pragma unroll
    for (int j = 0; j < PER; j++)
    {
      const int e = tid * PER + j;
      v[j] = e < num_experts ? CEILDIV(__atomic_load_n(&counts[e], __ATOMIC_RELAXED), block_size) * block_size : 0;
      local += v[j];
    }
    const int lane = tid & 63, wid = tid >> 6;
    int x = local;
#pragma unroll
    for (int o = 1; o < 64; o <<= 1)
    {
      const int y = __shfl_up(x, o, 64);
      if (lane >= o)
        x += y;
    }
    if (lane == 63)
      wsum[wid] = x;
    __syncthreads();
    int run = x - local;
    for (int w = 0; w < wid; w++)
      run += wsum[w];
#pragma unroll
    for (int j = 0; j < PER; j++)
    {
      const int e = tid * PER + j;
      if (e < num_experts)
        sh[e] = run;
      run += v[j];
    }
    if (tid == NT - 1)
      sh[num_experts] = run;
    __syncthreads();
    for (int i = tid; i <= num_experts; i += NT)
      seg_start[i] = sh[i];
    const int total = sh[num_experts];
    if (tid == 0)
      *total_tokens_post_pad = total;
    // expert_ids: each thread writes the blocks of its experts, then the tail blocks are zeroed
    const int num_blocks = total / block_size;
    const int max_m_blocks = CEILDIV(max_num_tokens_padded, block_size);
    for (int e = tid; e < num_experts; e += NT)
      for (int i = sh[e] / block_size; i < sh[e + 1] / block_size; i++)
        expert_ids[i] = e;
    for (int i = num_blocks + tid; i < max_m_blocks; i += NT)
      expert_ids[i] = 0;
    __syncthreads(); // sh / wsum are reused by a second scan
  }

  // Multi-block sgl align (replaces the single counting block of sgl_moe_align_block_size_kernel).
  // Every block histograms a slice of topk_ids in LDS (one global atomic per expert) and fills its
  // slice of the sorted_token_ids padding; the last block to finish does the padded scan(s).  DUAL
  // builds a second routing with block size block_size2 from the same counts (same slot order inside
  // every expert segment).  Valid experts are [0, num_experts), anything else (e.g. -1) is skipped.
  //   single: buf = counts[E] | cumsum[E + 1] | done[1]                 (cumsum = scatter cursor)
  //   dual:   buf = counts[E] | rank[E] | seg[E + 1] | seg2[E + 1] | done[1]
  // buf is zeroed by the caller.
  template <typename scalar_t, bool DUAL>
  __global__ void __launch_bounds__(256) sgl_moe_align_count_scan_kernel(
      const scalar_t *__restrict__ topk_ids, int32_t *__restrict__ buf, int32_t *__restrict__ sorted_token_ids,
      int32_t *__restrict__ expert_ids, int32_t *__restrict__ total_tokens_post_pad, int32_t num_experts,
      int32_t block_size, size_t numel, int32_t max_num_tokens_padded, int32_t *__restrict__ sorted_token_ids2,
      int32_t *__restrict__ expert_ids2, int32_t *__restrict__ total_tokens_post_pad2, int32_t block_size2,
      int32_t max_num_tokens_padded2)
  {
    constexpr int NT = 256;
    extern __shared__ int32_t sh[]; // histogram, then padded prefix [num_experts + 1]
    __shared__ int32_t wsum[NT / 64];
    __shared__ bool last;
    int32_t *counts = buf;
    int32_t *seg = DUAL ? buf + 2 * num_experts : buf + num_experts;
    int32_t *seg2 = buf + 3 * num_experts + 1;
    int32_t *done = DUAL ? buf + 4 * num_experts + 2 : buf + 2 * num_experts + 1;
    const int tid = threadIdx.x;

    for (int i = tid; i < num_experts; i += NT)
      sh[i] = 0;
    __syncthreads();
    const size_t stride = (size_t)gridDim.x * NT;
    for (size_t i = (size_t)blockIdx.x * NT + tid; i < numel; i += stride)
    {
      const int32_t e = static_cast<int32_t>(topk_ids[i]);
      if (e >= 0 && e < num_experts)
        atomicAdd(&sh[e], 1);
    }
    for (size_t i = (size_t)blockIdx.x * NT + tid; i < (size_t)max_num_tokens_padded; i += stride)
      sorted_token_ids[i] = static_cast<int32_t>(numel);
    if constexpr (DUAL)
      for (size_t i = (size_t)blockIdx.x * NT + tid; i < (size_t)max_num_tokens_padded2; i += stride)
        sorted_token_ids2[i] = static_cast<int32_t>(numel);
    __syncthreads();
    for (int i = tid; i < num_experts; i += NT)
      if (sh[i])
        atomicAdd(&counts[i], sh[i]);
    __threadfence();
    __syncthreads();
    if (tid == 0)
      last = atomicAdd(done, 1) == (int)gridDim.x - 1;
    __syncthreads();
    if (!last)
      return;
    __threadfence();
    sgl_moe_align_padded_scan(counts, sh, wsum, seg, expert_ids, total_tokens_post_pad, num_experts, block_size,
                              max_num_tokens_padded);
    if constexpr (DUAL)
      sgl_moe_align_padded_scan(counts, sh, wsum, seg2, expert_ids2, total_tokens_post_pad2, num_experts,
                                block_size2, max_num_tokens_padded2);
  }

  // Scatter for the multi-block align: each block takes PER * 256 consecutive slots, ranks them per
  // expert with LDS atomics and reserves its range of every expert segment with one global atomic
  // (on the cursor `cumsum`, or for DUAL on rank[] with the slot written to both routings at
  // seg[e] + rank and seg2[e] + rank).
  template <typename scalar_t, int PER, bool DUAL>
  __global__ void __launch_bounds__(256) sgl_moe_align_scatter_kernel(const scalar_t *__restrict__ topk_ids,
                                                                      int32_t *__restrict__ sorted_token_ids,
                                                                      int32_t *__restrict__ buf, int32_t num_experts,
                                                                      size_t numel,
                                                                      int32_t *__restrict__ sorted_token_ids2)
  {
    constexpr int NT = 256;
    extern __shared__ int32_t sh[]; // per-expert count, then the block's base in the segment
    int32_t *cursor = buf + num_experts; // rank[] (dual) or cumsum[] (single)
    const int32_t *seg = buf + 2 * num_experts;
    const int32_t *seg2 = buf + 3 * num_experts + 1;
    for (int i = threadIdx.x; i < num_experts; i += NT)
      sh[i] = 0;
    __syncthreads();
    const size_t base = (size_t)blockIdx.x * NT * PER;
    int32_t ex[PER], rk[PER];
#pragma unroll
    for (int j = 0; j < PER; j++)
    {
      const size_t i = base + (size_t)j * NT + threadIdx.x;
      ex[j] = i < numel ? static_cast<int32_t>(topk_ids[i]) : -1;
      rk[j] = (ex[j] >= 0 && ex[j] < num_experts) ? atomicAdd(&sh[ex[j]], 1) : 0;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < num_experts; i += NT)
      sh[i] = sh[i] ? atomicAdd(&cursor[i], sh[i]) : 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < PER; j++)
    {
      const size_t i = base + (size_t)j * NT + threadIdx.x;
      if (ex[j] >= 0 && ex[j] < num_experts)
      {
        const int32_t r = sh[ex[j]] + rk[j];
        if constexpr (DUAL)
        {
          sorted_token_ids[seg[ex[j]] + r] = static_cast<int32_t>(i);
          sorted_token_ids2[seg2[ex[j]] + r] = static_cast<int32_t>(i);
        }
        else
        {
          sorted_token_ids[r] = static_cast<int32_t>(i);
        }
      }
    }
  }

  template <typename scalar_t>
  __global__ void sgl_moe_token_sort_kernel(scalar_t *__restrict__ topk_ids,
                                            int32_t *sorted_token_ids,
                                            int32_t *cumsum_buffer,
                                            size_t numel)
  {
    const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = blockDim.x * gridDim.x;

    for (size_t i = tid; i < numel; i += stride)
    {
      int32_t expert_id = static_cast<int32_t>(topk_ids[i]);
      if (expert_id >= 0)
      {
        int32_t rank_post_pad = atomicAdd(&cumsum_buffer[expert_id], 1);
        sorted_token_ids[rank_post_pad] = i;
      }
    }
  }

  template <typename scalar_t, int TOPK>
  __global__ void moe_sum_kernel(
      scalar_t *__restrict__ out,         // [..., d]
      const scalar_t *__restrict__ input, // [..., topk, d]
      int32_t *__restrict__ topk_ids,
      const int d)
  {
    const int64_t token_idx = blockIdx.x;
    for (int64_t idx = threadIdx.x; idx < d; idx += blockDim.x)
    {
      scalar_t x = 0.0;
#pragma unroll
      for (int k = 0; k < TOPK; ++k)
      {
        if (topk_ids[token_idx * TOPK + k] != -1)
        {
          x += MOE_LDG(&input[token_idx * TOPK * d + k * d + idx]);
        }
      }
      out[token_idx * d + idx] = x;
    }
  }

  template <typename T>
  __device__ __forceinline__ T silu_kernel(const T &x)
  {
    // x * sigmoid(x)
    return (T)(((float)x) / (1.0f + expf((float)-x)));
  }

  template <typename scalar_t, scalar_t (*ACT_FN)(const scalar_t &),
            bool act_first>
  __device__ __forceinline__ scalar_t compute(const scalar_t &x,
                                              const scalar_t &y)
  {
    return act_first ? ACT_FN(x) * y : x * ACT_FN(y);
  }
  // Activation and gating kernel template.

  template <typename scalar_t, scalar_t (*ACT_FN)(const scalar_t &),
            bool act_first>
  __global__ void act_and_mul_kernel(
      scalar_t *__restrict__ out,         // [..., d]
      const scalar_t *__restrict__ input, // [..., 2, d]
      const int d)
  {
    const int64_t token_idx = blockIdx.x;
    for (int64_t idx = threadIdx.x; idx < d; idx += blockDim.x)
    {
      const scalar_t x = MOE_LDG(&input[token_idx * 2 * d + idx]);
      const scalar_t y = MOE_LDG(&input[token_idx * 2 * d + d + idx]);
      out[token_idx * d + idx] = compute<scalar_t, ACT_FN, act_first>(x, y);
    }
  }

  // -----------------------------------------------------------------------
  // CUB-optimized alignment kernel (ported from lightop).
  // Key improvements over the legacy kernel:
  //   1. atomicAdd – all threads count tokens in parallel
  //   2. hipcub::BlockScan – O(log N) prefix sum instead of serial O(N)
  //   3. All CUB_BLOCK_THREADS threads participate (vs num_experts only)
  // -----------------------------------------------------------------------
  template <typename scalar_t, int NUM_EXPERTS, int TOPK, int CUB_BLOCK_THREADS>
  __global__ void moe_align_block_size_kernel_opt_fused_cub(
      const scalar_t *__restrict__ topk_ids,
      int32_t *__restrict__ sorted_token_ids,
      int32_t *__restrict__ expert_ids,
      int32_t *__restrict__ total_tokens_post_pad,
      int32_t num_experts,
      int32_t block_size,
      size_t numel)
  {

    const size_t tid = threadIdx.x;
    const size_t stride = blockDim.x;

    __shared__ int32_t shared_counts[NUM_EXPERTS + 1];
    __shared__ int32_t raw_counts[NUM_EXPERTS];
    typedef hipcub::BlockScan<int32_t, CUB_BLOCK_THREADS> BlockScan;
    __shared__ typename BlockScan::TempStorage temp_storage;

    // ---- init counts ----
    for (int i = tid; i <= num_experts; i += stride)
      shared_counts[i] = 0;
    __syncthreads();

    // ---- parallel count via atomicAdd ----
    for (size_t i = tid; i < numel; i += stride)
    {
      int32_t expert_id = static_cast<int32_t>(topk_ids[i]);
      if (expert_id != -1)
        atomicAdd(&shared_counts[expert_id], 1);
    }
    __syncthreads();

    // ---- pad to block_size ----
    if (tid < num_experts)
    {
      int32_t cnt = shared_counts[tid];
      raw_counts[tid] = cnt;
      shared_counts[tid] = ((cnt + block_size - 1) / block_size) * block_size;
    }
    __syncthreads();

    // ---- exclusive prefix sum via hipcub::BlockScan ----
    int32_t my_padded = (tid < num_experts) ? shared_counts[tid] : 0;
    int32_t exclusive_prefix = 0;
    BlockScan(temp_storage).ExclusiveScan(my_padded, exclusive_prefix, 0, hipcub::Sum());

    if (tid == num_experts - 1)
    {
      *total_tokens_post_pad = exclusive_prefix + my_padded;
      shared_counts[num_experts] = exclusive_prefix + my_padded;
    }

    // store prefix sum back into shared_counts
    if (tid < num_experts)
      shared_counts[tid] = exclusive_prefix;
    __syncthreads();

    const int32_t total_padded = shared_counts[num_experts];
    const int32_t valid_m_blocks = CEILDIV(total_padded, block_size);
    const int32_t max_m_blocks = CEILDIV(
        static_cast<int32_t>(numel) + num_experts * (block_size - 1),
        block_size);
    for (int32_t i = valid_m_blocks + tid; i < max_m_blocks; i += stride)
    {
      expert_ids[i] = 0;
    }
    __syncthreads();

    // ---- assign expert_ids for each block ----
    if (tid < num_experts)
    {
      const int32_t expert_begin = shared_counts[tid];
      const int32_t expert_end = shared_counts[tid + 1];
      for (int32_t i = expert_begin; i < expert_end; i += block_size)
      {
        expert_ids[i / block_size] = tid;
      }

      for (int32_t i = expert_begin + raw_counts[tid]; i < expert_end; ++i)
      {
        sorted_token_ids[i] = static_cast<int32_t>(numel);
      }
    }
    __syncthreads();

    // ---- sort tokens ----
    for (size_t i = tid; i < numel; i += stride)
    {
      int32_t expert_id = static_cast<int32_t>(topk_ids[i]);
      if (expert_id != -1)
      {
        int32_t rank = atomicAdd(&shared_counts[expert_id], 1);
        sorted_token_ids[rank] = static_cast<int32_t>(i);
      }
    }
  }

} // namespace moe_c

// Helper macro: launch the CUB-optimized kernel for a given expert count.
// CUB_BLOCK_THREADS is set to NUM_EXPERTS to match hipcub::BlockScan requirement.
#define LAUNCH_FAST_ALIGN_KERNEL(NUM_EXPERTS)                     \
  do                                                              \
  {                                                               \
    constexpr int N = (NUM_EXPERTS);                              \
    constexpr int CUB_THREADS = N;                                \
    const size_t numel = topk_ids.numel();                        \
    int threads = 128;                                            \
    if (numel <= 256)                                             \
      threads = 128;                                              \
    else if (numel <= 512)                                        \
      threads = 256;                                              \
    else if (numel <= 1024)                                       \
      threads = 512;                                              \
    else                                                          \
      threads = 1024;                                             \
    if (threads < N)                                              \
      threads = N;                                                \
    if (CUB_THREADS != threads)                                   \
    {                                                             \
      /* Fall back to legacy kernel when thread count mismatch */ \
      break;                                                      \
    }                                                             \
    size_t shared_mem_size = (N + 1) * sizeof(int32_t);           \
    MOE_DISPATCH_INTEGRAL_TYPES(                                  \
        topk_ids.scalar_type(),                                   \
        "moe_align_block_size_kernel_opt_fused_cub", [&] {                      \
          auto kernel =                                                         \
              moe_c::moe_align_block_size_kernel_opt_fused_cub<                 \
                  scalar_t, N, 8, CUB_THREADS>;                                 \
          kernel<<<1, threads, shared_mem_size, stream>>>(                      \
              topk_ids.data_ptr<scalar_t>(),                                    \
              sorted_token_ids.data_ptr<int32_t>(),                             \
              experts_ids.data_ptr<int32_t>(),                                  \
              num_tokens_post_pad.data_ptr<int32_t>(),                          \
              static_cast<int32_t>(num_experts),                                \
              static_cast<int32_t>(block_size), numel); });    \
    return;                                                       \
  } while (0)

void moe_c_moe_align_block_size(torch::Tensor topk_ids, int64_t num_experts,
                                int64_t block_size, torch::Tensor sorted_token_ids,
                                torch::Tensor experts_ids,
                                torch::Tensor num_tokens_post_pad)
{
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  // ---- fast path: CUB-optimized kernel for common expert counts ----
  switch (num_experts)
  {
  case 128:
    LAUNCH_FAST_ALIGN_KERNEL(128);
    break;
  case 64:
    LAUNCH_FAST_ALIGN_KERNEL(64);
    break;
  case 256:
    LAUNCH_FAST_ALIGN_KERNEL(256);
    break;
  default: /* fall through to legacy kernel */
    break;
  }

  int device_max_shared_mem;
  auto dev = topk_ids.get_device();
  cudaDeviceGetAttribute(&device_max_shared_mem,
                         cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);

  const int32_t num_thread = max((int32_t)num_experts, WARP_SIZE);
  const int32_t shared_mem_i32 =
      ((num_thread + 1) * num_experts + (num_experts + 1)) * sizeof(int32_t);
  const int32_t shared_mem_i16 =
      ((num_thread + 1) * num_experts) * sizeof(uint16_t) +
      (num_experts + 1) * sizeof(int32_t);

  bool use_global_memory = false;
  bool use_i16 = false; // Use uint16_t for shared memory token counts
  if (shared_mem_i32 < device_max_shared_mem)
  {
    // Do nothing in this case. We're all set to use int32_t token counts
  }
  else if (shared_mem_i16 < device_max_shared_mem &&
           topk_ids.numel() <= 65535)
  {
    // when nelements of topk_ids is smaller than 65535 (max value of uint16),
    // element value of token_cnts would also smaller than 65535,
    // so we can use uint16 as dtype of token_cnts
    use_i16 = true;
  }
  else
  {
    use_global_memory = true;
  }

  if (use_global_memory)
  {
    MOE_DISPATCH_INTEGRAL_TYPES(
        topk_ids.scalar_type(), "moe_align_block_size_global_mem_kernel", [&]
        {
          auto options_int = torch::TensorOptions()
                                 .dtype(torch::kInt)
                                 .device(topk_ids.device());
          torch::Tensor cumsum_buffer =
              torch::zeros({num_experts + 1}, options_int);
          const int threads = 1024;
          const int scan_size = moe_c::next_pow2(static_cast<uint32_t>(num_experts));
          const int64_t max_num_tokens_padded = sorted_token_ids.numel();

          if (num_experts <= 1024) {
            const size_t shared_mem_size =
                (num_experts + (num_experts + 1) + scan_size) * sizeof(int32_t);
            auto kernel =
                moe_c::moe_align_block_size_global_mem_kernel<scalar_t>;
            kernel<<<2, threads, shared_mem_size, stream>>>(
                topk_ids.data_ptr<scalar_t>(),
                sorted_token_ids.data_ptr<int32_t>(),
                experts_ids.data_ptr<int32_t>(),
                num_tokens_post_pad.data_ptr<int32_t>(), num_experts, block_size,
                topk_ids.numel(), cumsum_buffer.data_ptr<int32_t>(), true,
                scan_size, static_cast<int32_t>(max_num_tokens_padded));
          } else {
            const int padded_num_experts =
                ((num_experts + WARP_SIZE - 1) / WARP_SIZE) * WARP_SIZE;
            const size_t shared_mem_size =
                (padded_num_experts + WARP_SIZE) * sizeof(int32_t);
            auto launch_v2 = [&](auto ept_tag) {
              constexpr int EPT = decltype(ept_tag)::value;
              auto kernel =
                  moe_c::moe_align_block_size_global_mem_kernel_v2<scalar_t, EPT>;
              kernel<<<2, threads, shared_mem_size, stream>>>(
                  topk_ids.data_ptr<scalar_t>(),
                  sorted_token_ids.data_ptr<int32_t>(),
                  experts_ids.data_ptr<int32_t>(),
                  num_tokens_post_pad.data_ptr<int32_t>(), num_experts,
                  padded_num_experts, block_size, topk_ids.numel(),
                  cumsum_buffer.data_ptr<int32_t>(), true,
                  static_cast<int32_t>(max_num_tokens_padded));
            };
            if (padded_num_experts <= 2048) {
              launch_v2(std::integral_constant<int, 2>{});
            } else if (padded_num_experts <= 4096) {
              launch_v2(std::integral_constant<int, 4>{});
            } else {
              launch_v2(std::integral_constant<int, 8>{});
            }
          }

          const int block_threads = 256;
          const int num_blocks =
              (topk_ids.numel() + block_threads - 1) / block_threads;
          const int max_blocks = 65535;
          const int actual_blocks = std::min(num_blocks, max_blocks);
          auto sort_kernel = moe_c::sgl_moe_token_sort_kernel<scalar_t>;
          sort_kernel<<<actual_blocks, block_threads, 0, stream>>>(
              topk_ids.data_ptr<scalar_t>(),
              sorted_token_ids.data_ptr<int32_t>(),
              cumsum_buffer.data_ptr<int32_t>(), topk_ids.numel()); });
  }
  else if (use_i16)
  {
    MOE_DISPATCH_INTEGRAL_TYPES(
        topk_ids.scalar_type(), "moe_align_block_size_kernel", [&]
        {
          // set dynamic shared mem
          auto kernel =
              moe_c::moe_align_block_size_kernel<scalar_t, uint16_t>;
          AT_CUDA_CHECK(MOE_DevFuncAttribute_SET_MaxDynamicSharedMemorySize(
              (void*)kernel, shared_mem_i16));
          kernel<<<1, num_thread, shared_mem_i16, stream>>>(
              topk_ids.data_ptr<scalar_t>(),
              sorted_token_ids.data_ptr<int32_t>(),
              experts_ids.data_ptr<int32_t>(),
              num_tokens_post_pad.data_ptr<int32_t>(), num_experts, block_size,
              topk_ids.numel()); });
  }
  else
  {
    MOE_DISPATCH_INTEGRAL_TYPES(
        topk_ids.scalar_type(), "moe_align_block_size_kernel", [&]
        {
          auto kernel =
              moe_c::moe_align_block_size_kernel<scalar_t, int32_t>;
          AT_CUDA_CHECK(MOE_DevFuncAttribute_SET_MaxDynamicSharedMemorySize(
              (void*)kernel, shared_mem_i32));
          kernel<<<1, num_thread, shared_mem_i32, stream>>>(
              topk_ids.data_ptr<scalar_t>(),
              sorted_token_ids.data_ptr<int32_t>(),
              experts_ids.data_ptr<int32_t>(),
              num_tokens_post_pad.data_ptr<int32_t>(), num_experts, block_size,
              topk_ids.numel()); });
  }
}

// scatter launch for PER slots per thread (1, 2, 4, 8 or 16)
template <typename scalar_t, bool DUAL>
static void moe_c_sgl_align_scatter(int per, int blocks, int threads, size_t lds, cudaStream_t stream,
                                    const scalar_t *ids, int32_t *sorted, int32_t *buf, int32_t ne, size_t numel,
                                    int32_t *sorted2)
{
  if (per == 16)
    moe_c::sgl_moe_align_scatter_kernel<scalar_t, 16, DUAL><<<blocks, threads, lds, stream>>>(ids, sorted, buf, ne, numel, sorted2);
  else if (per == 8)
    moe_c::sgl_moe_align_scatter_kernel<scalar_t, 8, DUAL><<<blocks, threads, lds, stream>>>(ids, sorted, buf, ne, numel, sorted2);
  else if (per == 4)
    moe_c::sgl_moe_align_scatter_kernel<scalar_t, 4, DUAL><<<blocks, threads, lds, stream>>>(ids, sorted, buf, ne, numel, sorted2);
  else if (per == 2)
    moe_c::sgl_moe_align_scatter_kernel<scalar_t, 2, DUAL><<<blocks, threads, lds, stream>>>(ids, sorted, buf, ne, numel, sorted2);
  else
    moe_c::sgl_moe_align_scatter_kernel<scalar_t, 1, DUAL><<<blocks, threads, lds, stream>>>(ids, sorted, buf, ne, numel, sorted2);
}

// Multi-block sgl align; sorted_token_ids2 != nullptr also builds the block_size2 routing (dual).
template <typename scalar_t>
static void moe_c_sgl_align_launch(const torch::Tensor &topk_ids, int64_t num_experts, int64_t block_size,
                                   torch::Tensor &sorted_token_ids, torch::Tensor &experts_ids,
                                   torch::Tensor &num_tokens_post_pad, int64_t block_size2,
                                   torch::Tensor *sorted_token_ids2, torch::Tensor *experts_ids2,
                                   torch::Tensor *num_tokens_post_pad2)
{
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const bool dual = sorted_token_ids2 != nullptr;
  auto options_int = torch::TensorOptions().dtype(torch::kInt).device(topk_ids.device());
  torch::Tensor buf = torch::zeros({(dual ? 4 : 2) * num_experts + (dual ? 3 : 2)}, options_int);
  const size_t numel = topk_ids.numel();
  const int64_t max_pad = sorted_token_ids.numel();
  const int64_t max_pad2 = dual ? sorted_token_ids2->numel() : 0;
  const int threads = 256;
  const int64_t work = std::max<int64_t>({(int64_t)numel, max_pad, max_pad2});
  const int count_blocks = (int)std::max<int64_t>(1, std::min<int64_t>(CEILDIV(work, threads * 4), 160));
  const int32_t ne = static_cast<int32_t>(num_experts);
  auto ids = topk_ids.data_ptr<scalar_t>();
  int32_t *sorted2 = dual ? sorted_token_ids2->data_ptr<int32_t>() : nullptr;
  int32_t *eids2 = dual ? experts_ids2->data_ptr<int32_t>() : nullptr;
  int32_t *ntp2 = dual ? num_tokens_post_pad2->data_ptr<int32_t>() : nullptr;
  if (dual)
    moe_c::sgl_moe_align_count_scan_kernel<scalar_t, true><<<count_blocks, threads, (num_experts + 1) * sizeof(int32_t), stream>>>(
        ids, buf.data_ptr<int32_t>(), sorted_token_ids.data_ptr<int32_t>(), experts_ids.data_ptr<int32_t>(),
        num_tokens_post_pad.data_ptr<int32_t>(), ne, static_cast<int32_t>(block_size), numel,
        static_cast<int32_t>(max_pad), sorted2, eids2, ntp2, static_cast<int32_t>(block_size2),
        static_cast<int32_t>(max_pad2));
  else
    moe_c::sgl_moe_align_count_scan_kernel<scalar_t, false><<<count_blocks, threads, (num_experts + 1) * sizeof(int32_t), stream>>>(
        ids, buf.data_ptr<int32_t>(), sorted_token_ids.data_ptr<int32_t>(), experts_ids.data_ptr<int32_t>(),
        num_tokens_post_pad.data_ptr<int32_t>(), ne, static_cast<int32_t>(block_size), numel,
        static_cast<int32_t>(max_pad), sorted2, eids2, ntp2, static_cast<int32_t>(block_size2),
        static_cast<int32_t>(max_pad2));
  if (numel == 0)
    return;
  // slots per scatter thread: as many as possible while keeping >= 160 blocks
  const size_t per_block = threads * 160;
  const int per = numel >= per_block * 16 ? 16 : numel >= per_block * 8 ? 8 : numel >= per_block * 4 ? 4
                                                 : numel >= per_block * 2 ? 2 : 1;
  const int scatter_blocks = (int)CEILDIV(numel, (size_t)threads * per);
  const size_t lds = num_experts * sizeof(int32_t);
  auto sorted = sorted_token_ids.data_ptr<int32_t>();
  auto b = buf.data_ptr<int32_t>();
  if (dual)
    moe_c_sgl_align_scatter<scalar_t, true>(per, scatter_blocks, threads, lds, stream, ids, sorted, b, ne, numel, sorted2);
  else
    moe_c_sgl_align_scatter<scalar_t, false>(per, scatter_blocks, threads, lds, stream, ids, sorted, b, ne, numel, sorted2);
}

void moe_c_sgl_moe_align_block_size(torch::Tensor topk_ids, int64_t num_experts,
                                    int64_t block_size,
                                    torch::Tensor sorted_token_ids,
                                    torch::Tensor experts_ids,
                                    torch::Tensor num_tokens_post_pad)
{
  TORCH_CHECK(num_experts == 256 || num_experts == 384 || num_experts == 896,
              "sgl_moe_align_block_size kernel only supports 256, 384 or 896 experts.");
  MOE_DISPATCH_INTEGRAL_TYPES(
      topk_ids.scalar_type(), "sgl_moe_align_block_size_kernel", [&]
      { moe_c_sgl_align_launch<scalar_t>(topk_ids, num_experts, block_size, sorted_token_ids, experts_ids,
                                         num_tokens_post_pad, 0, nullptr, nullptr, nullptr); });
}

void moe_c_moe_sum(torch::Tensor &input,   // [num_tokens, topk, hidden_size]
                   torch::Tensor &output,  // [num_tokens, hidden_size]
                   torch::Tensor topk_ids) // [num_tokens, top_k]
{
  const int hidden_size = input.size(-1);
  const int num_tokens = output.numel() / hidden_size;
  const int topk = input.size(1);

  dim3 grid(num_tokens);
  dim3 block(std::min(hidden_size, 1024));
  const at::cuda::OptionalCUDAGuard device_guard(device_of(output));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  torch::Tensor topk_ids_int32 = topk_ids.to(torch::kInt32);
  switch (topk)
  {
  case 2:
    MOE_DISPATCH_FLOATING_TYPES(input.scalar_type(), "moe_sum_kernel", [&]
                                { moe_c::moe_sum_kernel<scalar_t, 2><<<grid, block, 0, stream>>>(
                                      output.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(), topk_ids_int32.data_ptr<int32_t>(),
                                      hidden_size); });
    break;

  case 3:
    MOE_DISPATCH_FLOATING_TYPES(input.scalar_type(), "moe_sum_kernel", [&]
                                { moe_c::moe_sum_kernel<scalar_t, 3><<<grid, block, 0, stream>>>(
                                      output.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(), topk_ids_int32.data_ptr<int32_t>(),
                                      hidden_size); });
    break;

  case 4:
    MOE_DISPATCH_FLOATING_TYPES(input.scalar_type(), "moe_sum_kernel", [&]
                                { moe_c::moe_sum_kernel<scalar_t, 4><<<grid, block, 0, stream>>>(
                                      output.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(), topk_ids_int32.data_ptr<int32_t>(),
                                      hidden_size); });
    break;

  case 8:
    MOE_DISPATCH_FLOATING_TYPES(input.scalar_type(), "moe_sum_kernel", [&]
                                { moe_c::moe_sum_kernel<scalar_t, 8><<<grid, block, 0, stream>>>(
                                      output.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(), topk_ids_int32.data_ptr<int32_t>(),
                                      hidden_size); });
    break;

  default:
    at::sum_out(output, input, 1);
    break;
  }
}

namespace moe_c {

__device__ __forceinline__ int32_t ck_pack_route(int32_t route, int32_t topk) {
  int32_t tok = route / topk;
  int32_t k_idx = route - tok * topk;
  return (k_idx << 24) | tok;
}

__device__ __forceinline__ uint32_t ck_warp_bitonic_sort_u32(uint32_t val, int lane) {
#pragma unroll
  for (int k = 2; k <= 64; k <<= 1) {
    const bool asc = ((lane & k) == 0);
#pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      const uint32_t other = __shfl_xor(val, j, 64);
      const bool swap = ((lane & j) == 0) ? (asc ? (val > other) : (val < other))
                                          : (asc ? (val < other) : (val > other));
      val = swap ? other : val;
    }
  }
  return val;
}

__device__ __forceinline__ int32_t ck_warp_inclusive_sum(int32_t val, int lane) {
#pragma unroll
  for (int offset = 1; offset < 64; offset <<= 1) {
    const int32_t n = __shfl_up(val, offset, 64);
    if (lane >= offset) val += n;
  }
  return val;
}

template <int BLOCK_THREADS>
__device__ __forceinline__ int32_t ck_block_inclusive_sum(int32_t val, int32_t* s_warp_totals, int32_t& block_total) {
  constexpr int NUM_WARPS = BLOCK_THREADS / 64;
  const int lane = threadIdx.x & 63;
  const int wid = threadIdx.x >> 6;
  int32_t wsum = ck_warp_inclusive_sum(val, lane);
  if (lane == 63) {
    s_warp_totals[wid] = wsum;
  }
  __syncthreads();
  if (wid == 0) {
    int32_t wt = (lane < NUM_WARPS) ? s_warp_totals[lane] : 0;
    wt = ck_warp_inclusive_sum(wt, lane);
    if (lane < NUM_WARPS) s_warp_totals[lane] = wt;
  }
  __syncthreads();
  block_total = s_warp_totals[NUM_WARPS - 1];
  return (wid > 0) ? (wsum + s_warp_totals[wid - 1]) : wsum;
}

__global__ void __launch_bounds__(64)
fast_warp64_moe_align_ck_packed_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad,
    int32_t num_experts,
    int32_t block_size,
    int32_t num_routes,
    int32_t topk,
    int32_t num_tokens) {
  const int lane = threadIdx.x;
  uint32_t key = 0xFFFFFFFFu;
  if (lane < num_routes) {
    const int32_t e = topk_ids[lane];
    if (e >= 0 && e < num_experts) {
      key = (static_cast<uint32_t>(e) << 11) | static_cast<uint32_t>(lane);
    }
  }
  key = ck_warp_bitonic_sort_u32(key, lane);
  const bool valid = (key != 0xFFFFFFFFu);
  const uint32_t my_e = key >> 11;
  const uint32_t prev_key = __shfl_up(key, 1, 64);
  const int32_t is_start = valid ? ((lane == 0 || my_e != (prev_key >> 11)) ? 1 : 0) : 0;

  const int32_t run_id_p1 = ck_warp_inclusive_sum(is_start, lane);
  const int32_t total_runs = __shfl(run_id_p1, 63, 64);
  const int32_t valid_cnt_p = ck_warp_inclusive_sum(valid ? 1 : 0, lane);
  const int32_t total_valid = __shfl(valid_cnt_p, 63, 64);

  __shared__ int32_t s_run_start[65];
  __shared__ int32_t s_run_expert[64];
  __shared__ int32_t s_run_blk_off[65];

  if (valid && is_start) {
    const int32_t r = run_id_p1 - 1;
    s_run_start[r] = lane;
    s_run_expert[r] = static_cast<int32_t>(my_e);
  }
  if (lane == 0) {
    s_run_start[total_runs] = total_valid;
  }

  int32_t nb = 0;
  if (lane < total_runs) {
    const int32_t cnt = s_run_start[lane + 1] - s_run_start[lane];
    nb = (cnt + block_size - 1) / block_size;
  }
  const int32_t blk_inc = ck_warp_inclusive_sum(nb, lane);
  const int32_t blk_exc = blk_inc - nb;
  const int32_t total_blocks = __shfl(blk_inc, 63, 64);

  if (lane < total_runs) {
    s_run_blk_off[lane] = blk_exc;
    const int32_t e = s_run_expert[lane];
    for (int b = 0; b < nb; ++b) {
      expert_ids[blk_exc + b] = e;
    }
  }
  if (lane == 0) {
    *total_tokens_post_pad = total_blocks * block_size;
  }

  const int32_t total_padded = total_blocks * block_size;
  for (int pos = lane; pos < total_padded; pos += 64) {
    sorted_token_ids[pos] = num_tokens;
  }

  if (valid) {
    const int32_t r = run_id_p1 - 1;
    const int32_t off_in_run = lane - s_run_start[r];
    const int32_t out_pos = s_run_blk_off[r] * block_size + off_in_run;
    const int32_t route = static_cast<int32_t>(key & 0x7FFu);
    sorted_token_ids[out_pos] = ck_pack_route(route, topk);
  }
}

template <int BLOCK_THREADS>
__global__ void __launch_bounds__(BLOCK_THREADS)
fast_bitonic_moe_align_ck_packed_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad,
    int32_t num_experts,
    int32_t block_size,
    int32_t num_routes,
    int32_t topk,
    int32_t num_tokens) {
  __shared__ uint32_t s_keys[BLOCK_THREADS];
  __shared__ int32_t s_run_start[BLOCK_THREADS + 1];
  __shared__ int32_t s_run_expert[BLOCK_THREADS];
  __shared__ int32_t s_run_blk_off[BLOCK_THREADS + 1];
  __shared__ int32_t s_warp_totals[16];
  __shared__ int32_t s_total_valid;

  const int tid = threadIdx.x;
  const int lane = tid & 63;

  uint32_t key = 0xFFFFFFFFu;
  if (tid < num_routes) {
    const int32_t e = topk_ids[tid];
    if (e >= 0 && e < num_experts) {
      key = (static_cast<uint32_t>(e) << 11) | static_cast<uint32_t>(tid);
    }
  }

  const bool warp_desc = ((tid & 64) != 0);
#pragma unroll
  for (int k = 2; k <= 64; k <<= 1) {
    const bool asc = (k == 64) ? !warp_desc : (((lane & k) == 0) ^ warp_desc);
#pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      const uint32_t other = __shfl_xor(key, j, 64);
      const bool swap = ((lane & j) == 0) ? (asc ? (key > other) : (key < other))
                                          : (asc ? (key < other) : (key > other));
      key = swap ? other : key;
    }
  }

  s_keys[tid] = key;
  __syncthreads();

#pragma unroll
  for (int k = 128; k <= BLOCK_THREADS; k <<= 1) {
    const bool asc = ((tid & k) == 0);
    for (int j = k >> 1; j >= 64; j >>= 1) {
      const int partner = tid ^ j;
      const uint32_t a = s_keys[tid];
      const uint32_t b = s_keys[partner];
      const bool swap = ((tid & j) == 0) ? (asc ? (a > b) : (a < b))
                                         : (asc ? (a < b) : (a > b));
      __syncthreads();
      s_keys[tid] = swap ? b : a;
      __syncthreads();
    }
    uint32_t v = s_keys[tid];
#pragma unroll
    for (int j = 32; j > 0; j >>= 1) {
      const uint32_t other = __shfl_xor(v, j, 64);
      const bool swap = ((lane & j) == 0) ? (asc ? (v > other) : (v < other))
                                          : (asc ? (v < other) : (v > other));
      v = swap ? other : v;
    }
    s_keys[tid] = v;
    __syncthreads();
  }

  key = s_keys[tid];
  const bool valid = (key != 0xFFFFFFFFu);
  const uint32_t my_e = key >> 11;
  const int32_t is_start = valid ? ((tid == 0 || my_e != (s_keys[tid - 1] >> 11)) ? 1 : 0) : 0;

  int32_t total_runs = 0;
  const int32_t run_id_p1 = ck_block_inclusive_sum<BLOCK_THREADS>(is_start, s_warp_totals, total_runs);

  if (tid == 0) {
    s_total_valid = (s_keys[0] == 0xFFFFFFFFu) ? 0 : BLOCK_THREADS;
  }
  __syncthreads();

  if (valid) {
    if (is_start) {
      const int32_t r = run_id_p1 - 1;
      s_run_start[r] = tid;
      s_run_expert[r] = static_cast<int32_t>(my_e);
    }
    if (tid + 1 < BLOCK_THREADS && s_keys[tid + 1] == 0xFFFFFFFFu) {
      s_total_valid = tid + 1;
    }
  }
  __syncthreads();
  if (tid == 0) {
    s_run_start[total_runs] = s_total_valid;
  }
  __syncthreads();

  int32_t nb = 0;
  if (tid < total_runs) {
    const int32_t cnt = s_run_start[tid + 1] - s_run_start[tid];
    nb = (cnt + block_size - 1) / block_size;
  }
  int32_t total_blocks = 0;
  const int32_t blk_inc = ck_block_inclusive_sum<BLOCK_THREADS>(nb, s_warp_totals, total_blocks);
  const int32_t blk_exc = blk_inc - nb;

  if (tid < total_runs) {
    s_run_blk_off[tid] = blk_exc;
    const int32_t e = s_run_expert[tid];
    for (int b = 0; b < nb; ++b) {
      expert_ids[blk_exc + b] = e;
    }
  }
  if (tid == 0) {
    *total_tokens_post_pad = total_blocks * block_size;
  }

  const int32_t total_padded = total_blocks * block_size;
  for (int pos = tid; pos < total_padded; pos += BLOCK_THREADS) {
    sorted_token_ids[pos] = num_tokens;
  }
  __syncthreads();

  if (valid) {
    const int32_t r = run_id_p1 - 1;
    const int32_t off_in_run = tid - s_run_start[r];
    const int32_t out_pos = s_run_blk_off[r] * block_size + off_in_run;
    const int32_t route = static_cast<int32_t>(key & 0x7FFu);
    sorted_token_ids[out_pos] = ck_pack_route(route, topk);
  }
}

__global__ void pack_ck_routes_inplace_kernel(
    int32_t* __restrict__ sorted_token_ids,
    int32_t num_slots,
    int32_t topk) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_slots) {
    sorted_token_ids[idx] = ck_pack_route(sorted_token_ids[idx], topk);
  }
}

} // namespace moe_c

void moe_c_moe_align_block_size_ck_packed(torch::Tensor topk_ids,
                                          int64_t num_experts,
                                          int64_t block_size,
                                          torch::Tensor sorted_token_ids,
                                          torch::Tensor experts_ids,
                                          torch::Tensor num_tokens_post_pad) {
  const int32_t num_tokens = static_cast<int32_t>(topk_ids.size(0));
  const int32_t topk = static_cast<int32_t>(topk_ids.size(1));
  const int32_t num_routes = num_tokens * topk;
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  if (topk_ids.scalar_type() == at::ScalarType::Int &&
      num_routes <= 256 &&
      num_experts > 0 && num_experts < (1 << 20)) {
    if (num_routes <= 64) {
      moe_c::fast_warp64_moe_align_ck_packed_kernel<<<1, 64, 0, stream>>>(
          topk_ids.data_ptr<int32_t>(), sorted_token_ids.data_ptr<int32_t>(),
          experts_ids.data_ptr<int32_t>(), num_tokens_post_pad.data_ptr<int32_t>(),
          static_cast<int32_t>(num_experts), static_cast<int32_t>(block_size),
          num_routes, topk, num_tokens);
    } else if (num_routes <= 128) {
      moe_c::fast_bitonic_moe_align_ck_packed_kernel<128><<<1, 128, 0, stream>>>(
          topk_ids.data_ptr<int32_t>(), sorted_token_ids.data_ptr<int32_t>(),
          experts_ids.data_ptr<int32_t>(), num_tokens_post_pad.data_ptr<int32_t>(),
          static_cast<int32_t>(num_experts), static_cast<int32_t>(block_size),
          num_routes, topk, num_tokens);
    } else {
      moe_c::fast_bitonic_moe_align_ck_packed_kernel<256><<<1, 256, 0, stream>>>(
          topk_ids.data_ptr<int32_t>(), sorted_token_ids.data_ptr<int32_t>(),
          experts_ids.data_ptr<int32_t>(), num_tokens_post_pad.data_ptr<int32_t>(),
          static_cast<int32_t>(num_experts), static_cast<int32_t>(block_size),
          num_routes, topk, num_tokens);
    }
    return;
  }

  moe_c_moe_align_block_size(topk_ids, num_experts, block_size, sorted_token_ids,
                             experts_ids, num_tokens_post_pad);
  const int32_t num_slots = static_cast<int32_t>(sorted_token_ids.numel());
  const int threads = 256;
  const int blocks = (num_slots + threads - 1) / threads;
  moe_c::pack_ck_routes_inplace_kernel<<<blocks, threads, 0, stream>>>(
      sorted_token_ids.data_ptr<int32_t>(), num_slots, topk);
}

#define LAUNCH_ACTIVATION_GATE_KERNEL(KERNEL, ACT_FIRST)                                                                \
  int d = input.size(-1) / 2;                                                                                           \
  int64_t num_tokens = input.numel() / input.size(-1);                                                                  \
  dim3 grid(num_tokens);                                                                                                \
  dim3 block(std::min(d, 1024));                                                                                        \
  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));                                                     \
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();                                                         \
  MOE_DISPATCH_FLOATING_TYPES(                                                                                          \
      input.scalar_type(), "act_and_mul_kernel", [&] { moe_c::act_and_mul_kernel<scalar_t, KERNEL<scalar_t>, ACT_FIRST> \
                                                           <<<grid, block, 0, stream>>>(out.data_ptr<scalar_t>(),       \
                                                                                        input.data_ptr<scalar_t>(), d); });
