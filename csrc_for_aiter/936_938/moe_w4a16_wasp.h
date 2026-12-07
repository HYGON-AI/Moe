// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
//
// Warp-Specialized (WASP) MoE W4A16 (INT4 groupwise, GS=32 or GS=128) Prefill GEMM Kernel.
// Supports gfx936 and gfx938, both BF16 and FP16, both moe_align (sorting=1) and native CK
// sorting (sorting=0), and fused GEMM1 SiLU epilogue (Up / UpSilu / DownWeighted).
//
// Architecture Overview:
//   - BM = 64  : 2 Producer + 8 Consumer = 10 Waves (640 threads), 2 Blocks/CU = 16 Consumer waves/CU,
//                BN = 256, StageK = 64 (128B/row), 2-stage LDS = 16 KB/block (32 KB/CU).
//   - BM = 128 : 4 Producer + 8 Consumer = 12 Waves (768 threads), 1 Block/CU,
//                BN = 256, StageK = 64 (128B/row), 2-stage LDS = 32 KB/block.
//   - BM = 256 : 4 Producer + 8 Consumer = 12 Waves (768 threads), 1 Block/CU,
//                BN = 256, StageK = 64 (128B/row), 2-stage LDS = 64 KB/block.
#pragma once

#include "moe_w4a16_common.h"

namespace w4a16_wasp
{

using namespace w4a16_common;

typedef int32_t dword4_t __attribute__((ext_vector_type(4)));
typedef int32_t buffer_rsrc_t __attribute__((ext_vector_type(4)));

union AFragmentPack
{
    i32x2 k_frag[2];
    i32x4 vec;
    dword4_t raw_b128;
};

template <int BlockM, int WavesM = 1>
struct WaspTileConfig
{
    static_assert(BlockM == 64 || BlockM == 128 || BlockM == 256,
                  "W4A16 WASP supports BlockM 64, 128, or 256");
    static_assert(WavesM == 1 || WavesM == 2, "W4A16 WASP supports WavesM 1 or 2");
    static_assert(!(BlockM == 64 && WavesM == 2), "BlockM=64 uses WavesM=1");

    static constexpr int kBlockM = BlockM;
    static constexpr int kBlockN = 256; // physical B columns per CTA
    static constexpr int kStageK = 64;  // 64 x 2B = 128B per row
    static constexpr int kStageRowBytes = kStageK * 2;

    static constexpr int kProducerWaves = 4;
    static constexpr int kConsumerWaves = 8;
    static constexpr int kTotalWaves = kProducerWaves + kConsumerWaves;
    static constexpr int kBlockThreads = kTotalWaves * 64;
    static constexpr int kMinBlocksPerCu = 1;

    static constexpr int kProdSlabRows = kBlockM / kProducerWaves; // 16, 32, 64
    static constexpr int kProdRowLoads = kProdSlabRows / 8;        // 2, 4, 8

    static constexpr int kWavesM = WavesM;
    static constexpr int kWavesN = kConsumerWaves / kWavesM; // 8 or 4
    static constexpr int kWaveM = kBlockM / kWavesM;         // 64, 128, 256
    static constexpr int kWaveN = kBlockN / kWavesN;         // 32 or 64
    static constexpr int kSubTilesM = kWaveM / 16;           // 4, 8, 16
    static constexpr int kSubTilesN = kWaveN / 16;           // 2 or 4

    static constexpr int kLdsStages = 2;
    static constexpr size_t kASlabBytes = kProdSlabRows * kStageRowBytes;
    static constexpr size_t kAStageBytes = kProducerWaves * kASlabBytes;
    static constexpr int kSharedMemBytes = kLdsStages * kAStageBytes;
    static_assert(kSharedMemBytes <= 65536, "W4A16 WASP LDS exceeds 64 KB");
};

template <bool CkSorting>
__device__ __forceinline__ int resolve_routed_row(
    const int32_t *__restrict__ sorted_token_ids,
    int sorted_row,
    int sorted_token_lens,
    int orig_tokens,
    int real_topk)
{
    if (sorted_row >= sorted_token_lens)
        return -1;
    const uint32_t id = static_cast<uint32_t>(sorted_token_ids[sorted_row]);
    if constexpr (CkSorting)
    {
        const uint32_t token = id & 0xffffffu;
        const uint32_t slot = id >> 24;
        return (token < static_cast<uint32_t>(orig_tokens) &&
                slot < static_cast<uint32_t>(real_topk))
                   ? static_cast<int>(token * real_topk + slot)
                   : -1;
    }
    else
    {
        return id < static_cast<uint32_t>(orig_tokens * real_topk)
                   ? static_cast<int>(id)
                   : -1;
    }
}

__device__ __forceinline__ void sync_all_waves()
{
    __builtin_hcu_sched_barrier(0);
    asm volatile("s_barrier\n");
    __builtin_hcu_sched_barrier(0);
}

template <int Count = 0>
__device__ __forceinline__ void wait_vmem()
{
    __builtin_hcu_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(%0)\n" ::"n"(Count));
    __builtin_hcu_sched_barrier(0);
}

template <int Count = 0>
__device__ __forceinline__ void wait_lds()
{
    __builtin_hcu_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(%0)\n" ::"n"(Count));
    __builtin_hcu_sched_barrier(0);
}

template <bool CacheSwizzle = true>
__device__ __forceinline__ buffer_rsrc_t make_buffer_rsrc(
    const void *ptr, int stride, uint32_t size_bytes)
{
    buffer_rsrc_t rsrc;
    const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    rsrc[0] = static_cast<int32_t>(addr & 0xffffffffull);
    rsrc[1] = static_cast<int32_t>(addr >> 32);
    rsrc[2] = static_cast<int32_t>(size_bytes);
    rsrc[3] = 0x00020000;

    if constexpr (CacheSwizzle)
    {
        if (stride > 0 && (((stride & (stride - 1)) == 0) || ((stride & 127) == 0)))
        {
            uint32_t swz = (1u << 30) | (static_cast<uint32_t>(stride & 0x3fff) << 16);
            rsrc[1] |= static_cast<int32_t>(swz);
        }
    }
    return rsrc;
}

__device__ __forceinline__ void async_load_a_slab_x8_to_lds(
    buffer_rsrc_t rsrc,
    uint32_t voff0, uint32_t voff1, uint32_t voff2, uint32_t voff3,
    uint32_t voff4, uint32_t voff5, uint32_t voff6, uint32_t voff7,
    uint32_t lds_m0, uint32_t s_col_base)
{
    asm volatile(
        "s_mov_b32 m0, %8\n\t"
        "buffer_load_dwordx4 %0, %9, %10 offen lds\n\t"
        "s_add_u32 m0, m0, 0x400\n\t"
        "buffer_load_dwordx4 %1, %9, %10 offen lds\n\t"
        "s_add_u32 m0, m0, 0x400\n\t"
        "buffer_load_dwordx4 %2, %9, %10 offen lds\n\t"
        "s_add_u32 m0, m0, 0x400\n\t"
        "buffer_load_dwordx4 %3, %9, %10 offen lds\n\t"
        "s_add_u32 m0, m0, 0x400\n\t"
        "buffer_load_dwordx4 %4, %9, %10 offen lds\n\t"
        "s_add_u32 m0, m0, 0x400\n\t"
        "buffer_load_dwordx4 %5, %9, %10 offen lds\n\t"
        "s_add_u32 m0, m0, 0x400\n\t"
        "buffer_load_dwordx4 %6, %9, %10 offen lds\n\t"
        "s_add_u32 m0, m0, 0x400\n\t"
        "buffer_load_dwordx4 %7, %9, %10 offen lds\n"
        :
        : "v"(voff0), "v"(voff1), "v"(voff2), "v"(voff3),
          "v"(voff4), "v"(voff5), "v"(voff6), "v"(voff7),
          "s"(lds_m0), "s"(rsrc), "s"(s_col_base)
        : "memory", "m0");
}

__device__ __forceinline__ void async_load_a_slab_x4_to_lds(
    buffer_rsrc_t rsrc,
    uint32_t voff0, uint32_t voff1, uint32_t voff2, uint32_t voff3,
    uint32_t lds_m0, uint32_t s_col_base)
{
    asm volatile(
        "s_mov_b32 m0, %4\n\t"
        "buffer_load_dwordx4 %0, %5, %6 offen lds\n\t"
        "s_add_u32 m0, m0, 0x400\n\t"
        "buffer_load_dwordx4 %1, %5, %6 offen lds\n\t"
        "s_add_u32 m0, m0, 0x400\n\t"
        "buffer_load_dwordx4 %2, %5, %6 offen lds\n\t"
        "s_add_u32 m0, m0, 0x400\n\t"
        "buffer_load_dwordx4 %3, %5, %6 offen lds\n"
        :
        : "v"(voff0), "v"(voff1), "v"(voff2), "v"(voff3),
          "s"(lds_m0), "s"(rsrc), "s"(s_col_base)
        : "memory", "m0");
}

__device__ __forceinline__ void async_load_a_slab_x2_to_lds(
    buffer_rsrc_t rsrc,
    uint32_t voff0, uint32_t voff1,
    uint32_t lds_m0, uint32_t s_col_base)
{
    asm volatile(
        "s_mov_b32 m0, %2\n\t"
        "buffer_load_dwordx4 %0, %3, %4 offen lds\n\t"
        "s_add_u32 m0, m0, 0x400\n\t"
        "buffer_load_dwordx4 %1, %3, %4 offen lds\n"
        :
        : "v"(voff0), "v"(voff1),
          "s"(lds_m0), "s"(rsrc), "s"(s_col_base)
        : "memory", "m0");
}

template <int StageOffset>
__device__ __forceinline__ void lds_read_a_x16(uint32_t base, AFragmentPack *a_regs)
{
    static_assert(StageOffset >= 0 && StageOffset + 30720 <= 65535);
    asm volatile(
        "ds_read_b128 %0,  %16 offset:%c17\n\t"
        "ds_read_b128 %1,  %16 offset:%c18\n\t"
        "ds_read_b128 %2,  %16 offset:%c19\n\t"
        "ds_read_b128 %3,  %16 offset:%c20\n\t"
        "ds_read_b128 %4,  %16 offset:%c21\n\t"
        "ds_read_b128 %5,  %16 offset:%c22\n\t"
        "ds_read_b128 %6,  %16 offset:%c23\n\t"
        "ds_read_b128 %7,  %16 offset:%c24\n\t"
        "ds_read_b128 %8,  %16 offset:%c25\n\t"
        "ds_read_b128 %9,  %16 offset:%c26\n\t"
        "ds_read_b128 %10, %16 offset:%c27\n\t"
        "ds_read_b128 %11, %16 offset:%c28\n\t"
        "ds_read_b128 %12, %16 offset:%c29\n\t"
        "ds_read_b128 %13, %16 offset:%c30\n\t"
        "ds_read_b128 %14, %16 offset:%c31\n\t"
        "ds_read_b128 %15, %16 offset:%c32\n"
        : "=&v"(a_regs[0].raw_b128), "=&v"(a_regs[1].raw_b128),
          "=&v"(a_regs[2].raw_b128), "=&v"(a_regs[3].raw_b128),
          "=&v"(a_regs[4].raw_b128), "=&v"(a_regs[5].raw_b128),
          "=&v"(a_regs[6].raw_b128), "=&v"(a_regs[7].raw_b128),
          "=&v"(a_regs[8].raw_b128), "=&v"(a_regs[9].raw_b128),
          "=&v"(a_regs[10].raw_b128), "=&v"(a_regs[11].raw_b128),
          "=&v"(a_regs[12].raw_b128), "=&v"(a_regs[13].raw_b128),
          "=&v"(a_regs[14].raw_b128), "=&v"(a_regs[15].raw_b128)
        : "v"(base),
          "n"(StageOffset + 0), "n"(StageOffset + 2048),
          "n"(StageOffset + 4096), "n"(StageOffset + 6144),
          "n"(StageOffset + 8192), "n"(StageOffset + 10240),
          "n"(StageOffset + 12288), "n"(StageOffset + 14336),
          "n"(StageOffset + 16384), "n"(StageOffset + 18432),
          "n"(StageOffset + 20480), "n"(StageOffset + 22528),
          "n"(StageOffset + 24576), "n"(StageOffset + 26624),
          "n"(StageOffset + 28672), "n"(StageOffset + 30720)
        : "memory");
}

template <int StageOffset>
__device__ __forceinline__ void lds_read_a_x8(uint32_t base, AFragmentPack *a_regs)
{
    asm volatile(
        "ds_read_b128 %0, %8 offset:%c9\n\t"
        "ds_read_b128 %1, %8 offset:%c10\n\t"
        "ds_read_b128 %2, %8 offset:%c11\n\t"
        "ds_read_b128 %3, %8 offset:%c12\n\t"
        "ds_read_b128 %4, %8 offset:%c13\n\t"
        "ds_read_b128 %5, %8 offset:%c14\n\t"
        "ds_read_b128 %6, %8 offset:%c15\n\t"
        "ds_read_b128 %7, %8 offset:%c16\n"
        : "=&v"(a_regs[0].raw_b128), "=&v"(a_regs[1].raw_b128),
          "=&v"(a_regs[2].raw_b128), "=&v"(a_regs[3].raw_b128),
          "=&v"(a_regs[4].raw_b128), "=&v"(a_regs[5].raw_b128),
          "=&v"(a_regs[6].raw_b128), "=&v"(a_regs[7].raw_b128)
        : "v"(base),
          "n"(StageOffset + 0), "n"(StageOffset + 2048),
          "n"(StageOffset + 4096), "n"(StageOffset + 6144),
          "n"(StageOffset + 8192), "n"(StageOffset + 10240),
          "n"(StageOffset + 12288), "n"(StageOffset + 14336)
        : "memory");
}

template <int StageOffset>
__device__ __forceinline__ void lds_read_a_x4(uint32_t base, AFragmentPack *a_regs)
{
    asm volatile(
        "ds_read_b128 %0, %4 offset:%c5\n\t"
        "ds_read_b128 %1, %4 offset:%c6\n\t"
        "ds_read_b128 %2, %4 offset:%c7\n\t"
        "ds_read_b128 %3, %4 offset:%c8\n"
        : "=&v"(a_regs[0].raw_b128), "=&v"(a_regs[1].raw_b128),
          "=&v"(a_regs[2].raw_b128), "=&v"(a_regs[3].raw_b128)
        : "v"(base),
          "n"(StageOffset + 0), "n"(StageOffset + 2048),
          "n"(StageOffset + 4096), "n"(StageOffset + 6144)
        : "memory");
}

// ============================================================================
// Producer Waves: GMEM -> LDS A + Epilogue Routing/Weights
// ============================================================================

template <typename T, W4A16Epilogue Epilogue, int BlockM, bool CkSorting>
__device__ __forceinline__ void run_producer_waves(
    const T *__restrict__ input,
    const float *__restrict__ topk_weights,
    const int32_t *__restrict__ sorted_token_ids,
    int size_m,
    int size_k,
    int sorted_token_lens,
    int orig_tokens,
    int real_topk,
    int producer_id,
    int block_m_idx,
    int lane_id)
{
    using Cfg = WaspTileConfig<BlockM>;
    constexpr bool FirstStage = Epilogue != W4A16Epilogue::DownWeighted;

    const int num_k_stages = size_k / Cfg::kStageK;
    const int lda_bytes = size_k * static_cast<int>(sizeof(T));
    const int slab_row0 = block_m_idx * Cfg::kBlockM + producer_id * Cfg::kProdSlabRows;

    buffer_rsrc_t a_rsrc = make_buffer_rsrc<true>(
        input, lda_bytes, static_cast<uint32_t>(size_m * lda_bytes));

    const int row_in_group = lane_id >> 3;
    const int k_swizzle_off = ((lane_id & 7) ^ row_in_group) * 16;

    uint32_t a_row_voff[Cfg::kProdRowLoads];
#pragma unroll
    for (int i = 0; i < Cfg::kProdRowLoads; ++i)
    {
        const int route = resolve_routed_row<CkSorting>(
            sorted_token_ids, slab_row0 + row_in_group + i * 8, sorted_token_lens, orig_tokens, real_topk);
        const int src_row = FirstStage ? (route / real_topk) : route;
        a_row_voff[i] = (route >= 0)
                            ? static_cast<uint32_t>(src_row * lda_bytes + k_swizzle_off)
                            : 0x80000000u;
    }

    constexpr uint32_t kStageBytes = static_cast<uint32_t>(Cfg::kAStageBytes);
    const uint32_t prod_lds_off = static_cast<uint32_t>(producer_id * Cfg::kASlabBytes);

    const int epilogue_route = (lane_id < Cfg::kProdSlabRows)
                                   ? resolve_routed_row<CkSorting>(
                                         sorted_token_ids, slab_row0 + lane_id, sorted_token_lens, orig_tokens, real_topk)
                                   : -1;
    const uint32_t epilogue_lds_base = static_cast<uint32_t>((num_k_stages & 1) * kStageBytes);

    auto issue_a_stage = [&](int k_stage, int lds_stage) {
        const uint32_t s_col_base = static_cast<uint32_t>(k_stage * Cfg::kStageRowBytes);
        const uint32_t lds_m0 = prod_lds_off + static_cast<uint32_t>(lds_stage) * kStageBytes;
        if constexpr (Cfg::kProdRowLoads == 8)
        {
            async_load_a_slab_x8_to_lds(
                a_rsrc,
                a_row_voff[0], a_row_voff[1], a_row_voff[2], a_row_voff[3],
                a_row_voff[4], a_row_voff[5], a_row_voff[6], a_row_voff[7],
                lds_m0, s_col_base);
        }
        else if constexpr (Cfg::kProdRowLoads == 4)
        {
            async_load_a_slab_x4_to_lds(
                a_rsrc,
                a_row_voff[0], a_row_voff[1], a_row_voff[2], a_row_voff[3],
                lds_m0, s_col_base);
        }
        else
        {
            async_load_a_slab_x2_to_lds(
                a_rsrc,
                a_row_voff[0], a_row_voff[1],
                lds_m0, s_col_base);
        }
    };

    issue_a_stage(0, 0);
    sync_all_waves();
    wait_vmem<0>();
    sync_all_waves();

#pragma unroll 1
    for (int k_stage = 0; k_stage + 2 < num_k_stages; ++k_stage)
    {
        const int next_stage = k_stage + 1;
        issue_a_stage(next_stage, next_stage & 1);
        sync_all_waves();
        wait_vmem<0>();
        sync_all_waves();
    }

    if (num_k_stages >= 2)
    {
        const int last_stage = num_k_stages - 1;
        issue_a_stage(last_stage, last_stage & 1);
        sync_all_waves();
        wait_vmem<0>();
        sync_all_waves();
    }

    sync_all_waves();
    if (lane_id < Cfg::kProdSlabRows)
    {
        const uint32_t row_lds_addr = epilogue_lds_base +
                                      static_cast<uint32_t>((producer_id * Cfg::kProdSlabRows + lane_id) * sizeof(int32_t));
        asm volatile("ds_write_b32 %0, %1\n\t" ::"v"(row_lds_addr), "v"(epilogue_route) : "memory");
        if constexpr (!FirstStage)
        {
            const float wt = epilogue_route >= 0 ? topk_weights[epilogue_route] : 0.0f;
            asm volatile("ds_write_b32 %0, %1 offset:%c2\n\t"
                         :: "v"(row_lds_addr), "v"(wt), "n"(BlockM * sizeof(int32_t))
                         : "memory");
        }
    }
    wait_lds<0>();
    sync_all_waves();
    sync_all_waves();
}

// ============================================================================
// Consumer Waves: Ping-Pong Phase-A / Phase-B + Epilogue
// ============================================================================

template <typename T, int GS, W4A16Epilogue Epilogue, int BlockM, int WavesM>
__device__ __forceinline__ void run_consumer_waves(
    const uint32_t *__restrict__ qweight,
    T *__restrict__ output,
    const T *__restrict__ weight_scale,
    const int32_t *__restrict__ expert_ids,
    int size_n,
    int size_k,
    int consumer_id,
    int8_t *lds_base,
    int block_m_idx,
    int block_n_idx,
    int lane_id)
{
    using Cfg = WaspTileConfig<BlockM, WavesM>;
    constexpr bool GEMM2 = Epilogue == W4A16Epilogue::DownWeighted;
    constexpr bool SILU = Epilogue == W4A16Epilogue::UpSilu;
    constexpr int kSubTilesN = Cfg::kSubTilesN;
    constexpr int kOutTilesN = SILU ? kSubTilesN / 2 : kSubTilesN;
    constexpr bool kPairedOut = (kOutTilesN >= 2);
    constexpr int kBlockOutN = SILU ? Cfg::kBlockN / 2 : Cfg::kBlockN;
    constexpr int kWaveOutN = SILU ? Cfg::kWaveN / 2 : Cfg::kWaveN;
    constexpr bool kPermA = !std::is_same_v<T, __hip_bfloat16>;

    const int lane_row = lane_id & 15;
    const int lane_kg = lane_id >> 4;
    const int num_k_stages = size_k / Cfg::kStageK;
    const int steps128 = size_k / 128;
    const int groups = size_k / GS;
    const int n_tile_stride = steps128 * 1024;
    const int b_voff_wasp = ((lane_kg >> 1) * 16 + lane_row) * 16 + (lane_kg & 1) * 8;

    const int32_t expert_id = __builtin_hcu_readfirstlane(expert_ids[block_m_idx]);
    const uint32_t *expert_b_ptr = qweight + static_cast<size_t>(expert_id) * size_n * (size_k / 8);
    const T *expert_s_ptr = weight_scale + static_cast<size_t>(expert_id) * size_n * groups;

    const __amdgpu_buffer_rsrc_t rsrc_b = make_rsrc(expert_b_ptr);
    const __amdgpu_buffer_rsrc_t rsrc_s = make_rsrc(expert_s_ptr);

    const int wave_m_idx = consumer_id / Cfg::kWavesN;
    const int wave_n_idx = consumer_id % Cfg::kWavesN;
    const int block_out_col0 = block_n_idx * kBlockOutN;
    const int wave_out_col0 = block_out_col0 + wave_n_idx * kWaveOutN;
    const int up_rows = SILU ? (size_n / 2) : 0;

    // Unified N-tile-major pre-shuffled layout: [E, N/16, K/128, 4(lk), 16(lrow), 4(u)]
    auto b_wcol = [&](int t, int j) -> int {
        const bool is_up = SILU && (t >= kOutTilesN);
        const int ot = is_up ? (t - kOutTilesN) : t;
        return wave_out_col0 + ot * 16 + j + (is_up ? up_rows : 0);
    };

    int b_ntile_base[kSubTilesN];
    int s_row_base[kSubTilesN];
#pragma unroll
    for (int t = 0; t < kSubTilesN; ++t)
    {
        const int n_tile = b_wcol(t, 0) >> 4;
        b_ntile_base[t] = __builtin_hcu_readfirstlane(n_tile * n_tile_stride);
        s_row_base[t] = b_wcol(t, lane_row) * groups;
    }

    f32x4 acc_o[Cfg::kSubTilesM * kSubTilesN];
#pragma unroll
    for (int i = 0; i < Cfg::kSubTilesM * kSubTilesN; ++i)
        acc_o[i] = f32x4{0.f, 0.f, 0.f, 0.f};

    AFragmentPack a_regs[Cfg::kSubTilesM];
    u32x2 b_raw[2][kSubTilesN];
    uint32_t s_raw[2][kSubTilesN];

    const int row_swz = lane_row & 7;
    const size_t wave_a_row_off =
        static_cast<size_t>(wave_m_idx * Cfg::kWaveM + lane_row) * Cfg::kStageRowBytes;
    const uint32_t a_lds_h0 = static_cast<uint32_t>(
        reinterpret_cast<size_t>(lds_base) + wave_a_row_off + ((2 * lane_kg) ^ row_swz) * 16);
    const uint32_t a_lds_h1 = static_cast<uint32_t>(
        reinterpret_cast<size_t>(lds_base) + wave_a_row_off + ((2 * lane_kg + 1) ^ row_swz) * 16);

    auto read_a_half_from_lds = [&]<int StageOffset>(uint32_t addr) {
        if constexpr (Cfg::kSubTilesM == 16)
            lds_read_a_x16<StageOffset>(addr, a_regs);
        else if constexpr (Cfg::kSubTilesM == 8)
            lds_read_a_x8<StageOffset>(addr, a_regs);
        else
            lds_read_a_x4<StageOffset>(addr, a_regs);
    };

    auto prefetch_b_and_s = [&]<int BufIdx>(int k_stage) {
        const int b_k_soff = __builtin_hcu_readfirstlane(k_stage * 512);
        const int s_k_idx = (GS == 32)
                                ? (((k_stage & 1) * 2 + (lane_kg >> 1)) * steps128 + (k_stage >> 1))
                                : (k_stage >> 1);
#pragma unroll
        for (int t = 0; t < kSubTilesN; ++t)
        {
            b_raw[BufIdx][t] = __builtin_bit_cast(
                u32x2, __builtin_hcu_raw_buffer_load_b64(rsrc_b, b_voff_wasp, b_ntile_base[t] + b_k_soff, 0));
            s_raw[BufIdx][t] = static_cast<uint32_t>(
                __builtin_hcu_raw_buffer_load_b16(rsrc_s, (s_row_base[t] + s_k_idx) * static_cast<int>(sizeof(T)), 0, 0));
        }
    };

    auto compute_mmac_half = [&]<int BufIdx>(int k_half) {
        if constexpr (kPermA)
        {
#pragma unroll
            for (int m = 0; m < Cfg::kSubTilesM; ++m)
                a_regs[m].vec = permute_a_pairs(a_regs[m].vec);
        }
        i32x4 b_tiles[kSubTilesN];
#pragma unroll
        for (int t = 0; t < kSubTilesN; ++t)
            b_tiles[t] = dequant8<T>(b_raw[BufIdx][t][k_half], make_scale<T>(s_raw[BufIdx][t]));
#pragma unroll
        for (int m = 0; m < Cfg::kSubTilesM; ++m)
#pragma unroll
            for (int t = 0; t < kSubTilesN; ++t)
            {
                const int acc_idx = m * kSubTilesN + t;
                acc_o[acc_idx] = mmac<T>(i32x2{b_tiles[t][0], b_tiles[t][1]}, a_regs[m].k_frag[0], acc_o[acc_idx]);
            }
#pragma unroll
        for (int m = 0; m < Cfg::kSubTilesM; ++m)
#pragma unroll
            for (int t = 0; t < kSubTilesN; ++t)
            {
                const int acc_idx = m * kSubTilesN + t;
                acc_o[acc_idx] = mmac<T>(i32x2{b_tiles[t][2], b_tiles[t][3]}, a_regs[m].k_frag[1], acc_o[acc_idx]);
            }
    };

    auto run_phase_a_stage = [&]<int CurStage>(int k_stage) {
        constexpr int NextBuf = CurStage ^ 1;
        constexpr int StageOffset = CurStage * static_cast<int>(Cfg::kAStageBytes);

        read_a_half_from_lds.template operator()<StageOffset>(a_lds_h0);
        wait_lds<0>();
        wait_vmem<0>();
        compute_mmac_half.template operator()<CurStage>(0);
        sync_all_waves();

        read_a_half_from_lds.template operator()<StageOffset>(a_lds_h1);
        if (k_stage + 1 < num_k_stages)
            prefetch_b_and_s.template operator()<NextBuf>(k_stage + 1);
        wait_lds<0>();
        compute_mmac_half.template operator()<CurStage>(1);
        sync_all_waves();
    };

    auto run_phase_b_stage = [&]<int CurStage, bool IsFirst>(int k_stage) {
        constexpr int PrevOrNextBuf = CurStage ^ 1;
        constexpr int StageOffset = CurStage * static_cast<int>(Cfg::kAStageBytes);

        if constexpr (!IsFirst)
        {
            wait_lds<0>();
            compute_mmac_half.template operator()<PrevOrNextBuf>(1);
        }
        read_a_half_from_lds.template operator()<StageOffset>(a_lds_h0);
        sync_all_waves();

        wait_lds<0>();
        wait_vmem<0>();
        compute_mmac_half.template operator()<CurStage>(0);

        read_a_half_from_lds.template operator()<StageOffset>(a_lds_h1);
        if (k_stage + 1 < num_k_stages)
            prefetch_b_and_s.template operator()<PrevOrNextBuf>(k_stage + 1);
        sync_all_waves();
    };

    prefetch_b_and_s.template operator()<0>(0);
    sync_all_waves();
    wait_vmem<0>();
    sync_all_waves();

    const bool is_phase_b = (WavesM == 1) ? (consumer_id >= 4) : ((consumer_id & 1) != 0);

    if (!is_phase_b)
    {
#pragma unroll 1
        for (int k = 0; k < num_k_stages; k += 2)
        {
            run_phase_a_stage.template operator()<0>(k);
            if (k + 1 < num_k_stages)
                run_phase_a_stage.template operator()<1>(k + 1);
        }
    }
    else
    {
        run_phase_b_stage.template operator()<0, true>(0);
#pragma unroll 1
        for (int k = 1; k < num_k_stages - 1; k += 2)
        {
            run_phase_b_stage.template operator()<1, false>(k);
            run_phase_b_stage.template operator()<0, false>(k + 1);
        }
        run_phase_b_stage.template operator()<1, false>(num_k_stages - 1);
        wait_lds<0>();
        compute_mmac_half.template operator()<1>(1);
    }

    const uint32_t epilogue_lds_base =
        static_cast<uint32_t>((num_k_stages & 1) * static_cast<int>(Cfg::kAStageBytes));
    sync_all_waves();
    sync_all_waves();

    const int32_t *route_lds = reinterpret_cast<const int32_t *>(lds_base + epilogue_lds_base);
    const float *wt_lds = reinterpret_cast<const float *>(route_lds + BlockM);
    const int row_start = wave_m_idx * Cfg::kWaveM;
    const int n_out = SILU ? (size_n / 2) : size_n;

    constexpr int kBatchTilesM = (WavesM == 1 && Cfg::kSubTilesM >= 4) ? 4 : 2;
#pragma unroll
    for (int m_base = 0; m_base < Cfg::kSubTilesM; m_base += kBatchTilesM)
    {
        int32_t dst_row[kBatchTilesM][4];
        float row_wt[kBatchTilesM][4];
#pragma unroll
        for (int m = 0; m < kBatchTilesM; ++m)
        {
#pragma unroll
            for (int r = 0; r < 4; ++r)
            {
                const int sorted_row = row_start + (m_base + m) * 16 + r * 4 + lane_kg;
                dst_row[m][r] = route_lds[sorted_row];
                if constexpr (GEMM2)
                    row_wt[m][r] = wt_lds[sorted_row];
            }
        }
        asm volatile("" ::: "memory");

#pragma unroll
        for (int m = 0; m < kBatchTilesM; ++m)
        {
#pragma unroll
            for (int r = 0; r < 4; ++r)
            {
                const int row_id = dst_row[m][r];
                if (row_id < 0)
                    continue;
#pragma unroll
                for (int ot = 0; ot < kOutTilesN; ++ot)
                {
                    const int idx = (m_base + m) * kSubTilesN + ot;
                    float val = acc_o[idx][r];
                    if constexpr (SILU)
                        val = silu_mul<T>(val, acc_o[idx + kOutTilesN][r]);
                    else if constexpr (GEMM2)
                        val *= row_wt[m][r];
                    const uint32_t packed = pack2<T>(val, 0.0f);
                    const uint16_t out16 = static_cast<uint16_t>(packed & 0xffffu);
                    const int col = wave_out_col0 + ot * 16 + lane_row;
                    *reinterpret_cast<uint16_t *>(
                        output + static_cast<size_t>(row_id) * n_out + col) = out16;
                }
            }
        }
    }

    sync_all_waves();
}

template <typename T, int GS, W4A16Epilogue Epilogue, int BlockM, int WavesM, bool CkSorting>
__global__ void __launch_bounds__(
    (WaspTileConfig<BlockM, WavesM>::kBlockThreads),
    (WaspTileConfig<BlockM, WavesM>::kMinBlocksPerCu)) moe_w4a16_wasp_kernel(
    const T *__restrict__ input,
    const uint32_t *__restrict__ qweight,
    T *__restrict__ output,
    const T *__restrict__ weight_scale,
    const float *__restrict__ topk_weights,
    const int32_t *__restrict__ sorted_token_ids,
    const int32_t *__restrict__ expert_ids,
    const int32_t *__restrict__ num_tokens_post_pad,
    int size_m,
    int size_n,
    int size_k,
    int sorted_token_lens,
    int orig_tokens,
    int real_topk)
{
    using Cfg = WaspTileConfig<BlockM, WavesM>;
    const int num_n_blocks = size_n / Cfg::kBlockN;
    const int num_m_blocks = gridDim.y;

    int block_n_idx = static_cast<int>(blockIdx.x);
    int block_m_idx = static_cast<int>(blockIdx.y);

    if constexpr (BlockM == 128)
    {
        constexpr int kGroupM = 4;
        const int linear_id = block_m_idx * num_n_blocks + block_n_idx;
        const int group_size = kGroupM * num_n_blocks;
        const int group_id = linear_id / group_size;
        const int first_m = group_id * kGroupM;
        const int group_m = min(kGroupM, num_m_blocks - first_m);
        const int local_id = linear_id - group_id * group_size;
        block_m_idx = first_m + (local_id % group_m);
        block_n_idx = local_id / group_m;
    }

    const int valid_post_pad = __builtin_hcu_readfirstlane(num_tokens_post_pad[0]);
    if (block_m_idx * Cfg::kBlockM >= valid_post_pad)
        return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane_id = tid & 63;

    extern __shared__ int8_t smem[];

    if (wave_id < Cfg::kProducerWaves)
    {
        run_producer_waves<T, Epilogue, BlockM, CkSorting>(
            input, topk_weights, sorted_token_ids,
            size_m, size_k, sorted_token_lens, orig_tokens, real_topk,
            wave_id, block_m_idx, lane_id);
    }
    else
    {
        run_consumer_waves<T, GS, Epilogue, BlockM, WavesM>(
            qweight, output, weight_scale, expert_ids,
            size_n, size_k,
            wave_id - Cfg::kProducerWaves, smem, block_m_idx, block_n_idx, lane_id);
    }
}

} // namespace w4a16_wasp

template <typename T, int GS, W4A16Epilogue Epilogue, int BlockM, int WavesM, bool CkSorting>
void launch_moe_w4a16_wasp(const GemmParams_w4a16<T> &p)
{
    using Cfg = w4a16_wasp::WaspTileConfig<BlockM, WavesM>;
    constexpr bool GEMM2 = Epilogue == W4A16Epilogue::DownWeighted;
    TORCH_CHECK(p.size_n > 0 && p.size_n % Cfg::kBlockN == 0,
                "moe_w4a16 wasp: size_n=", p.size_n, " must be a positive multiple of ", Cfg::kBlockN);
    TORCH_CHECK(p.size_k > 0 && p.size_k % 128 == 0,
                "moe_w4a16 wasp: size_k=", p.size_k, " must be a positive multiple of 128");
    TORCH_CHECK(!GEMM2 || p.topk_weights != nullptr, "moe_w4a16 wasp gemm2 needs topk_weights");

    const int num_m_blocks = DIVIDE(static_cast<int>(p.sorted_token_lens), BlockM);
    if (num_m_blocks == 0)
        return;

    const int real_topk = static_cast<int>(p.real_topk);
    const int orig_tokens = GEMM2 ? (static_cast<int>(p.size_m) / real_topk) : static_cast<int>(p.size_m);

    dim3 grid(p.size_n / Cfg::kBlockN, num_m_blocks, 1);
    dim3 block(Cfg::kBlockThreads, 1, 1);
    const hipStream_t stream = at::cuda::getCurrentHIPStream();

    w4a16_wasp::moe_w4a16_wasp_kernel<T, GS, Epilogue, BlockM, WavesM, CkSorting>
        <<<grid, block, Cfg::kSharedMemBytes, stream>>>(
            p.ptr_A, p.ptr_B0, p.ptr_C, p.ptr_B_scale,
            GEMM2 ? p.topk_weights : nullptr,
            p.sorted_token_ids, p.expert_ids, p.num_tokens_post_pad_ptr,
            static_cast<int>(p.size_m), static_cast<int>(p.size_n), static_cast<int>(p.size_k),
            static_cast<int>(p.sorted_token_lens), orig_tokens, real_topk);
}
