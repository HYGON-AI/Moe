// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
//
// Warp-Specialized (WASP) MoE W8A8 FP8 (per-token / per-channel) GEMM Kernel.
// Supports gfx938 (native FP8 MMAC + lit/lts), gfx92a (native FP8 MMAC),
// and compiles cleanly on gfx936 (compile-time fallback; no native FP8 MMAC).
//
// Architecture Overview (12 Waves / Block = 768 Threads, 1 Block / CU):
//   - Block Tile:  BM = 128 or 256, BN = 256, StageK = 128, 2-stage LDS for A.
//   - Producer (4 waves, 1 per SIMD):
//       Computes MoE token routing once, streams A slabs directly GMEM -> LDS
//       via `buffer_load_dwordx4 ... offen lds` (zero VGPRs for A payload) with
//       16B XOR swizzle, then reuses the idle LDS stage to preload epilogue
//       row scales, column scales, and routed row indices.
//   - Consumer Phase-A (4 waves, 1 per SIMD) & Phase-B (4 waves, 1 per SIMD):
//       Both groups read XOR-swizzled A from LDS (`ds_read_b128`, 0 bank conflict)
//       and stream Marlin pair32 B directly GMEM/L2 -> VGPR double buffer
//       (`buffer_load_dwordx4`), executing FP8 MMAC (`16x16x32`, FP32 acc).
//       Phase-A and Phase-B are staggered by half a K-stage (64 cols) across
//       each `s_barrier` so while one consumer stalls on LDS/VMEM return, the
//       other consumer on the same SIMD saturates the MMAC pipeline.
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <ATen/hip/HIPContext.h>
#include <torch/extension.h>
#include <cstdint>
#include <type_traits>

namespace moe_c_w8a8_fp8_wasp {

using bhalf_t = __hip_bfloat16;

// ============================================================================
// 1. Parameters & MoE Token Routing
// ============================================================================

template<bool FirstStage, bool CkSorting>
struct MoeWaspParams {
    const void* __restrict__ a_ptr;        // FP8 input activations [M, K]
    const void* __restrict__ b_ptr;        // FP8 Marlin pair32 weights [E, N, K]
    void* __restrict__ d_ptr;              // BF16/FP16 output [M * topk, N]
    const float* __restrict__ scale_a_ptr; // per-token scale_a [M]
    const float* __restrict__ scale_b_ptr; // per-channel scale_b [E, N]
    const int32_t* __restrict__ sorted_token_ids;
    const int32_t* __restrict__ expert_ids;
    const int32_t* __restrict__ num_tokens_post_pad;
    const float* __restrict__ topk_weights; // GEMM2 only: [M_orig * topk]
    int original_tokens;
    int real_topk;
    int m;
    int n;
    int k;
    int a_stride;
    int d_stride;
    float alpha;
};

// Decode sorted_token_ids[sorted_row] into a flat routed row in [0, orig*topk),
// or -1 if this row is padding.
template<bool FirstStage, bool CkSorting>
__device__ __forceinline__ int resolve_routed_row(
    const MoeWaspParams<FirstStage, CkSorting>& p, int sorted_row) {
    const uint32_t id = static_cast<uint32_t>(p.sorted_token_ids[sorted_row]);
    if constexpr (CkSorting) {
        const uint32_t token = id & 0xffffffu;
        const uint32_t slot  = id >> 24;
        return (token < static_cast<uint32_t>(p.original_tokens) &&
                slot  < static_cast<uint32_t>(p.real_topk))
            ? static_cast<int>(token * p.real_topk + slot)
            : -1;
    } else {
        return id < static_cast<uint32_t>(p.original_tokens * p.real_topk)
            ? static_cast<int>(id)
            : -1;
    }
}

// ============================================================================
// 2. Vector Types & WASP Tile Geometry
// ============================================================================

using fp32x4_t = __attribute__((__vector_size__(4 * sizeof(float)))) float;
using fp32x2_t = __attribute__((__vector_size__(2 * sizeof(float)))) float;
using fp8x8_t  = __attribute__((__vector_size__(8 * sizeof(int8_t)))) int8_t;
using i32x4_t  = __attribute__((__vector_size__(4 * sizeof(int32_t)))) int32_t;
using u16x2_t  = __attribute__((__vector_size__(2 * sizeof(uint16_t)))) uint16_t;

typedef int32_t dword4_t      __attribute__((ext_vector_type(4)));
typedef int32_t buffer_rsrc_t __attribute__((ext_vector_type(4)));

// 16-byte register pack for one A subtile (16x64 FP8 split across 64 lanes):
// each lane holds 16 FP8 bytes = two 8-byte MMAC A fragments (k=0..31, 32..63).
union AFragmentPack {
    fp8x8_t  k_frag[2];
    dword4_t raw_b128;
};

// 64-byte register pack for one B wave-N tile (32 cols x 128 K):
// 4 x 16B loads = 8 x 8B MMAC B fragments covering k_half in {0, 1} and pair in {0, 1}.
union BFragmentPack {
    dword4_t raw_b128[4];
    fp8x8_t  k_frag[8];
};

template<int BlockM, int WavesM = 1>
struct WaspTileConfig {
    static_assert(BlockM == 64 || BlockM == 128 || BlockM == 256,
                  "WASP supports BlockM 64, 128, or 256");
    static_assert(WavesM == 1 || WavesM == 2, "WASP supports WavesM 1 or 2");
    static_assert(!(BlockM == 64 && WavesM == 2), "BlockM=64 uses WavesM=1");

    // Block tile dimensions
    static constexpr int kBlockM = BlockM;
    static constexpr int kBlockN = 256;
    static constexpr int kStageK = 128;

    // Wave specialization layout: 4 Producer + 8 Consumer = 12 Waves (3/SIMD)
    static constexpr int kProducerWaves = 4;
    static constexpr int kConsumerWaves = 8;
    static constexpr int kTotalWaves    = kProducerWaves + kConsumerWaves;
    static constexpr int kBlockThreads  = kTotalWaves * 64;

    // Producer partition: each producer wave owns BM / 4 consecutive A rows
    static constexpr int kProdSlabRows = kBlockM / kProducerWaves;
    static constexpr int kProdRowLoads = kProdSlabRows / 8; // 8 rows per buffer_load_lds

    // Consumer partition: 8 consumers arranged as (WavesM x WavesN)
    static constexpr int kWavesM     = WavesM;
    static constexpr int kWavesN     = kConsumerWaves / kWavesM; // 8 or 4
    static constexpr int kWaveM      = kBlockM / kWavesM;        // 256/128/64
    static constexpr int kWaveN      = kBlockN / kWavesN;        // 32 or 64
    static constexpr int kMmacM      = 16;
    static constexpr int kMmacN      = 16;
    static constexpr int kSubTilesM  = kWaveM / kMmacM;          // 16, 8, or 4
    static constexpr int kSubTilesN  = kWaveN / kMmacN;          // 2 or 4

    // Double-buffered LDS exclusively for A (64 KB for BM=256, 32 KB for BM=128)
    static constexpr int    kLdsStages    = 2;
    static constexpr size_t kASlabBytes   = kProdSlabRows * kStageK;
    static constexpr size_t kAStageBytes  = kProducerWaves * kASlabBytes;
    static constexpr int    kSharedMemBytes = kLdsStages * kAStageBytes;
};

__device__ __forceinline__ constexpr int ceil_div(int a, int b) {
    return (a + b - 1) / b;
}

// ============================================================================
// 3. Sync & Low-Level ISA Primitives (gfx938 / gfx92a / gfx936)
// ============================================================================

__device__ __forceinline__ void sync_all_waves() {
    __builtin_hcu_sched_barrier(0);
    asm volatile("s_barrier\n");
    __builtin_hcu_sched_barrier(0);
}

template<int Count = 0>
__device__ __forceinline__ void wait_vmem() {
    __builtin_hcu_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(%0)\n" :: "n"(Count));
    __builtin_hcu_sched_barrier(0);
}

template<int Count = 0>
__device__ __forceinline__ void wait_lds() {
    __builtin_hcu_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(%0)\n" :: "n"(Count));
    __builtin_hcu_sched_barrier(0);
}

// FP8 16x16x32 MMAC with FP32 accumulation (lit=0, 4-interleave layout).
// Note: caller passes (B, A, acc) so output tile is transposed in registers,
// placing 2 adjacent N-columns in the same lane for coalesced 32-bit stores.
__device__ __forceinline__ fp32x4_t mmac_fp8_16x16x32(
    const fp8x8_t& lhs, const fp8x8_t& rhs, const fp32x4_t& acc) {
#if defined(__gfx938__)
    return __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(lhs, rhs, acc, 0, 0);
#elif defined(__gfx92a__)
    return __builtin_hcu_mmac_f32_16x16x32_fp8_fp8(lhs, rhs, acc);
#else
    // gfx936 has no native FP8 MMAC instruction; keep clean multi-arch compile.
    (void)lhs;
    (void)rhs;
    return acc;
#endif
}

// Packed 2x FP32 multiply using verified 4-cycle pk_mul_f32 on 936/938.
__device__ __forceinline__ fp32x2_t mul_f32x2(const fp32x2_t& a, const fp32x2_t& b) {
#if defined(__gfx938__) || defined(__gfx936__)
    return __builtin_hcu_pk_mul_f32(a, b);
#else
    return a * b;
#endif
}

// Downcast 2x FP32 -> packed 32-bit BF16x2 or FP16x2.
template<typename OutT>
__device__ __forceinline__ u16x2_t pack_f32x2_to_out(const fp32x2_t& val) {
    if constexpr (std::is_same_v<OutT, bhalf_t>) {
#if defined(__gfx938__) || defined(__gfx92a__)
        auto packed = __builtin_hcu_cvt_pk_bf16_f32(val[0], val[1], false);
        return __builtin_bit_cast(u16x2_t, packed);
#elif defined(__gfx936__)
        // Branchless RNE FP32 -> BF16 conversion for gfx936.
        const auto cvt_one = [](float f) -> uint32_t {
            const uint32_t bits    = __builtin_bit_cast(uint32_t, f);
            const uint32_t rounded = bits + 0x7fffu + ((bits >> 16) & 1u);
            const uint32_t special = bits | (uint32_t((bits & 0xffffu) != 0) << 16);
            const uint32_t mask    = -uint32_t((bits & 0x7f800000u) == 0x7f800000u);
            return ((rounded & ~mask) | (special & mask)) >> 16;
        };
        const uint32_t packed = cvt_one(val[0]) | (cvt_one(val[1]) << 16);
        return __builtin_bit_cast(u16x2_t, packed);
#else
        const __hip_bfloat16_raw lo = __hip_bfloat16(val[0]);
        const __hip_bfloat16_raw hi = __hip_bfloat16(val[1]);
        const uint32_t packed = static_cast<uint32_t>(lo.x) |
                                (static_cast<uint32_t>(hi.x) << 16);
        return __builtin_bit_cast(u16x2_t, packed);
#endif
    } else {
        static_assert(std::is_same_v<OutT, __half>, "Only BF16 and FP16 outputs supported");
#if defined(__gfx938__)
        auto packed = __builtin_hcu_cvt_pk_f16_f32(val[0], val[1], false, 0);
        return __builtin_bit_cast(u16x2_t, packed);
#else
        __half2 h2 = __float22half2_rn(make_float2(val[0], val[1]));
        return __builtin_bit_cast(u16x2_t, h2);
#endif
    }
}

// Construct a 128-bit buffer descriptor (SRSRC).
// Enables L1 cache swizzle when stride is a power-of-two / 128B-aligned.
template<bool CacheSwizzle = true>
__device__ __forceinline__ buffer_rsrc_t make_buffer_rsrc(
    const void* ptr, int stride, uint32_t size_bytes) {
    buffer_rsrc_t rsrc;
    const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    rsrc[0] = static_cast<int32_t>(addr & 0xffffffffull);
    rsrc[1] = static_cast<int32_t>(addr >> 32);
    rsrc[2] = static_cast<int32_t>(size_bytes);
    rsrc[3] = 0x00020000;

    if constexpr (CacheSwizzle) {
        if (stride > 0 && (((stride & (stride - 1)) == 0) || ((stride & 127) == 0))) {
            uint32_t swz = (1u << 30) | (static_cast<uint32_t>(stride & 0x3fff) << 16);
            rsrc[1] |= static_cast<int32_t>(swz);
        }
    }
    return rsrc;
}

// Producer: stream 8 x 1KB (64 rows x 128B) directly GMEM -> LDS via M0.
__device__ __forceinline__ void async_load_a_slab_x8_to_lds(
    buffer_rsrc_t rsrc,
    uint32_t voff0, uint32_t voff1, uint32_t voff2, uint32_t voff3,
    uint32_t voff4, uint32_t voff5, uint32_t voff6, uint32_t voff7,
    uint32_t lds_m0, uint32_t s_col_base) {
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

// Producer: stream 4 x 1KB (32 rows x 128B) directly GMEM -> LDS via M0.
__device__ __forceinline__ void async_load_a_slab_x4_to_lds(
    buffer_rsrc_t rsrc,
    uint32_t voff0, uint32_t voff1, uint32_t voff2, uint32_t voff3,
    uint32_t lds_m0, uint32_t s_col_base) {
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

// Producer: stream 2 x 1KB (16 rows x 128B) directly GMEM -> LDS via M0 (BM=64).
__device__ __forceinline__ void async_load_a_slab_x2_to_lds(
    buffer_rsrc_t rsrc,
    uint32_t voff0, uint32_t voff1,
    uint32_t lds_m0, uint32_t s_col_base) {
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

// Consumer: load 4 x 16B (one 32-col x 128-K Marlin pair32 tile) directly into
// VGPRs with zero redundant s_nop (b_rsrc is invariant across the K-loop).
__device__ __forceinline__ void load_b_pair32_tile_to_reg(
    buffer_rsrc_t rsrc,
    dword4_t& dst_h0_p0, dword4_t& dst_h0_p1,
    dword4_t& dst_h1_p0, dword4_t& dst_h1_p1,
    int voff_p0, int voff_p1,
    int soff_h0, int soff_h1) {
    asm volatile(
        "buffer_load_dwordx4 %0, %4, %6, %7 offen offset:0\n\t"
        "buffer_load_dwordx4 %1, %5, %6, %7 offen offset:0\n\t"
        "buffer_load_dwordx4 %2, %4, %6, %8 offen offset:0\n\t"
        "buffer_load_dwordx4 %3, %5, %6, %8 offen offset:0\n"
        : "=&v"(dst_h0_p0), "=&v"(dst_h0_p1),
          "=&v"(dst_h1_p0), "=&v"(dst_h1_p1)
        : "v"(voff_p0), "v"(voff_p1),
          "s"(rsrc), "s"(soff_h0), "s"(soff_h1)
        : "memory");
}

// Consumer: issue 16 / 8 / 4 back-to-back bank-conflict-free ds_read_b128
// covering all M subtiles (stride = 16 rows * 128B = 2048B between subtiles).
template<int StageOffset>
__device__ __forceinline__ void lds_read_a_x16(
    uint32_t base, AFragmentPack* a_regs) {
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
        : "=&v"(a_regs[0].raw_b128),  "=&v"(a_regs[1].raw_b128),
          "=&v"(a_regs[2].raw_b128),  "=&v"(a_regs[3].raw_b128),
          "=&v"(a_regs[4].raw_b128),  "=&v"(a_regs[5].raw_b128),
          "=&v"(a_regs[6].raw_b128),  "=&v"(a_regs[7].raw_b128),
          "=&v"(a_regs[8].raw_b128),  "=&v"(a_regs[9].raw_b128),
          "=&v"(a_regs[10].raw_b128), "=&v"(a_regs[11].raw_b128),
          "=&v"(a_regs[12].raw_b128), "=&v"(a_regs[13].raw_b128),
          "=&v"(a_regs[14].raw_b128), "=&v"(a_regs[15].raw_b128)
        : "v"(base),
          "n"(StageOffset + 0),     "n"(StageOffset + 2048),
          "n"(StageOffset + 4096),  "n"(StageOffset + 6144),
          "n"(StageOffset + 8192),  "n"(StageOffset + 10240),
          "n"(StageOffset + 12288), "n"(StageOffset + 14336),
          "n"(StageOffset + 16384), "n"(StageOffset + 18432),
          "n"(StageOffset + 20480), "n"(StageOffset + 22528),
          "n"(StageOffset + 24576), "n"(StageOffset + 26624),
          "n"(StageOffset + 28672), "n"(StageOffset + 30720)
        : "memory");
}

template<int StageOffset>
__device__ __forceinline__ void lds_read_a_x8(
    uint32_t base, AFragmentPack* a_regs) {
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
          "n"(StageOffset + 0),     "n"(StageOffset + 2048),
          "n"(StageOffset + 4096),  "n"(StageOffset + 6144),
          "n"(StageOffset + 8192),  "n"(StageOffset + 10240),
          "n"(StageOffset + 12288), "n"(StageOffset + 14336)
        : "memory");
}

template<int StageOffset>
__device__ __forceinline__ void lds_read_a_x4(
    uint32_t base, AFragmentPack* a_regs) {
    asm volatile(
        "ds_read_b128 %0, %4 offset:%c5\n\t"
        "ds_read_b128 %1, %4 offset:%c6\n\t"
        "ds_read_b128 %2, %4 offset:%c7\n\t"
        "ds_read_b128 %3, %4 offset:%c8\n"
        : "=&v"(a_regs[0].raw_b128), "=&v"(a_regs[1].raw_b128),
          "=&v"(a_regs[2].raw_b128), "=&v"(a_regs[3].raw_b128)
        : "v"(base),
          "n"(StageOffset + 0),    "n"(StageOffset + 2048),
          "n"(StageOffset + 4096), "n"(StageOffset + 6144)
        : "memory");
}

// ============================================================================
// 4. Producer Wave Pipeline (Waves 0..3: GMEM -> LDS A + Epilogue Metadata)
// ============================================================================

template<bool FirstStage, bool CkSorting, int BlockM>
__device__ __forceinline__ void run_producer_waves(
    const MoeWaspParams<FirstStage, CkSorting>& params,
    int producer_id,
    int block_m_idx,
    int block_n_idx,
    int lane_id) {
    using Cfg = WaspTileConfig<BlockM>;

    const int num_k_stages = ceil_div(params.k, Cfg::kStageK);
    const int lda          = params.a_stride;
    const int slab_row0    = block_m_idx * Cfg::kBlockM + producer_id * Cfg::kProdSlabRows;

    buffer_rsrc_t a_rsrc = make_buffer_rsrc<true>(
        params.a_ptr, lda, static_cast<uint32_t>(params.m * lda));

    // 64 lanes cover 8 rows x 8 16B-chunks (= 8 x 128B = 1 KB per load).
    // XOR swizzle spreads 16B chunks across LDS banks to avoid bank conflicts.
    const int row_in_group = lane_id >> 3;
    const int k_swizzle_off = ((lane_id & 7) ^ row_in_group) * 16;

    // Precompute per-row GMEM offsets once for the entire K-loop.
    // Padded rows use 0x80000000 so buffer_load safely returns 0 (out-of-bounds).
    uint32_t a_row_voff[Cfg::kProdRowLoads];
#pragma unroll
    for (int i = 0; i < Cfg::kProdRowLoads; ++i) {
        const int route = resolve_routed_row(params, slab_row0 + row_in_group + i * 8);
        const int src_row = FirstStage ? (route / params.real_topk) : route;
        a_row_voff[i] = (route >= 0)
            ? static_cast<uint32_t>(src_row * lda + k_swizzle_off)
            : 0x80000000u;
    }

    constexpr uint32_t kStageBytes = static_cast<uint32_t>(Cfg::kAStageBytes);
    const uint32_t prod_lds_off    = static_cast<uint32_t>(producer_id * Cfg::kASlabBytes);

    // Prepare epilogue scale & route preload addresses while A descriptor is live.
    const int32_t expert_id = __builtin_hcu_readfirstlane(params.expert_ids[block_m_idx]);
    // The opposite LDS stage after the last K-stage is free for epilogue metadata.
    const uint32_t epilogue_lds_base = static_cast<uint32_t>((num_k_stages & 1) * kStageBytes);
    const uint32_t col_scale_tid_off = (static_cast<uint32_t>(lane_id) << 2)
                                     + static_cast<uint32_t>(producer_id * 256);

    const int scale_route = (lane_id < Cfg::kProdSlabRows)
        ? resolve_routed_row(params, slab_row0 + lane_id) : -1;
    const int scale_a_row = FirstStage ? (scale_route / params.real_topk) : scale_route;
    const uint32_t scale_a_voff = (scale_route >= 0)
        ? static_cast<uint32_t>(scale_a_row * sizeof(float))
        : 0x80000000u;
    const uint32_t scale_b_voff = static_cast<uint32_t>(block_n_idx * Cfg::kBlockN * sizeof(float))
                                + col_scale_tid_off;

    uint32_t col_scale_lds_addr = 0;
    asm volatile("v_add_u32_e32 %0, %1, %2"
                 : "=v"(col_scale_lds_addr)
                 : "v"(col_scale_tid_off), "v"(epilogue_lds_base));

    buffer_rsrc_t sa_rsrc = make_buffer_rsrc<false>(
        params.scale_a_ptr, sizeof(float), static_cast<uint32_t>(params.m * sizeof(float)));
    buffer_rsrc_t sb_rsrc = make_buffer_rsrc<false>(
        params.scale_b_ptr + static_cast<int64_t>(expert_id) * params.n,
        sizeof(float), static_cast<uint32_t>(params.n * sizeof(float)));

    auto issue_a_stage = [&](int k_stage, int lds_stage) {
        const uint32_t s_col_base = static_cast<uint32_t>(k_stage * Cfg::kStageK);
        const uint32_t lds_m0     = prod_lds_off + static_cast<uint32_t>(lds_stage) * kStageBytes;
        if constexpr (Cfg::kProdRowLoads == 8) {
            async_load_a_slab_x8_to_lds(
                a_rsrc,
                a_row_voff[0], a_row_voff[1], a_row_voff[2], a_row_voff[3],
                a_row_voff[4], a_row_voff[5], a_row_voff[6], a_row_voff[7],
                lds_m0, s_col_base);
        } else if constexpr (Cfg::kProdRowLoads == 4) {
            async_load_a_slab_x4_to_lds(
                a_rsrc,
                a_row_voff[0], a_row_voff[1], a_row_voff[2], a_row_voff[3],
                lds_m0, s_col_base);
        } else {
            async_load_a_slab_x2_to_lds(
                a_rsrc,
                a_row_voff[0], a_row_voff[1],
                lds_m0, s_col_base);
        }
    };

    // Prologue: load K-stage 0 into LDS stage 0 (2 barriers match consumer init).
    issue_a_stage(0, 0);
    sync_all_waves();
    wait_vmem<0>();
    sync_all_waves();

    // Main K-loop: 2 barriers per K-stage matching Phase-A / Phase-B consumers.
#pragma unroll 1
    for (int k_stage = 0; k_stage + 2 < num_k_stages; ++k_stage) {
        const int next_stage = k_stage + 1;
        issue_a_stage(next_stage, next_stage & 1);
        sync_all_waves();
        wait_vmem<0>();
        sync_all_waves();
    }

    // Last K-stage load (when K >= 256).
    if (num_k_stages >= 2) {
        const int last_stage = num_k_stages - 1;
        issue_a_stage(last_stage, last_stage & 1);
        sync_all_waves();
        wait_vmem<0>();
        sync_all_waves();
    }

    // Epilogue metadata preload into the idle LDS stage:
    //   [0 .. BM-1]            : float   row_scale (with topk_weight fused in Stage2)
    //   [BM .. BM+255]         : float   col_scale (BN = 256)
    //   [BM+256 .. 2*BM+255]   : int32_t routed_row
    sync_all_waves();
    float sa = 0.0f, sb = 0.0f;
    const uint32_t zero_soff = 0;
    asm volatile("buffer_load_dword %0, %1, %2, %3 offen offset:0\n\t"
                 : "=&v"(sa) : "v"(scale_a_voff), "s"(sa_rsrc), "s"(zero_soff) : "memory");
    asm volatile("buffer_load_dword %0, %1, %2, %3 offen offset:0\n\t"
                 : "=&v"(sb) : "v"(scale_b_voff), "s"(sb_rsrc), "s"(zero_soff) : "memory");
    wait_vmem<0>();

    if constexpr (!FirstStage) {
        if (scale_route >= 0) {
            sa *= params.topk_weights[scale_route];
        }
    }
    if (lane_id < Cfg::kProdSlabRows) {
        const uint32_t row_lds_addr = epilogue_lds_base
            + static_cast<uint32_t>((producer_id * Cfg::kProdSlabRows + lane_id) * sizeof(float));
        asm volatile("ds_write_b32 %0, %1\n\t"
                     :: "v"(row_lds_addr), "v"(sa) : "memory");
        asm volatile("ds_write_b32 %0, %1 offset:%c2\n\t"
                     :: "v"(row_lds_addr), "v"(scale_route),
                        "n"((BlockM + Cfg::kBlockN) * sizeof(float)) : "memory");
    }
    asm volatile("ds_write_b32 %0, %1 offset:%c2\n\t"
                 :: "v"(col_scale_lds_addr), "v"(sb),
                    "n"(BlockM * sizeof(float)) : "memory");
    wait_lds<0>();
    sync_all_waves(); // Publish epilogue metadata to consumers
    sync_all_waves(); // Match consumer final barrier
}

// ============================================================================
// 5. Consumer Epilogue & Mainloop (Waves 4..11: Ping-Pong Phase-A / Phase-B)
// ============================================================================

template<typename OutT, int WavesM, bool UseBufferStore, int BlockM>
__device__ __forceinline__ void writeback_epilogue(
    OutT* output,
    int ldd,
    int col_base,
    int consumer_id,
    int lane_id,
    const fp32x4_t* acc_o,
    const float* epilogue_lds,
    float alpha) {
    using Cfg = WaspTileConfig<BlockM, WavesM>;
    static_assert(sizeof(OutT) == 2, "WASP epilogue writes 2-byte BF16/FP16 elements");

    const int lane_n_pair = lane_id & 15; // 16 pairs = 32 N columns per wave
    const int lane_m_grp  = lane_id >> 4; // 4 rows per 16x16 MMAC output tile

    const int wave_m_idx = consumer_id / Cfg::kWavesN;
    const int wave_n_idx = consumer_id % Cfg::kWavesN;
    const int row_start  = wave_m_idx * Cfg::kWaveM;
    const int col_start  = wave_n_idx * Cfg::kWaveN + lane_n_pair * 2;

    // Load adjacent pair of column scales once per N-tile.
    fp32x2_t col_scale[WavesM];
#pragma unroll
    for (int nt = 0; nt < WavesM; ++nt) {
        col_scale[nt] = *reinterpret_cast<const fp32x2_t*>(
            epilogue_lds + BlockM + col_start + nt * 32);
    }

    buffer_rsrc_t output_rsrc;
    if constexpr (UseBufferStore) {
        output_rsrc = make_buffer_rsrc<false>(output, 0, 0x80000000u);
    }

    const int32_t* route_lds = reinterpret_cast<const int32_t*>(
        epilogue_lds + BlockM + Cfg::kBlockN);
    constexpr int kBatchTilesM = (WavesM == 1) ? 4 : 2;

#pragma unroll
    for (int m_base = 0; m_base < Cfg::kSubTilesM; m_base += kBatchTilesM) {
        float row_scale[kBatchTilesM][4];
        int32_t dst_row[kBatchTilesM][4];

        // Batch LDS loads for row scales and routed output rows.
#pragma unroll
        for (int m = 0; m < kBatchTilesM; ++m) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int sorted_row = row_start + (m_base + m) * 16 + r * 4 + lane_m_grp;
                row_scale[m][r] = epilogue_lds[sorted_row];
                dst_row[m][r]   = route_lds[sorted_row];
            }
        }
        asm volatile("" ::: "memory");

#pragma unroll
        for (int m = 0; m < kBatchTilesM; ++m) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (dst_row[m][r] < 0) continue; // Skip padded rows before VALU/store
                const float row_alpha = row_scale[m][r] * alpha;
                const fp32x2_t row_alpha_v2 = {row_alpha, row_alpha};
#pragma unroll
                for (int nt = 0; nt < WavesM; ++nt) {
                    const int acc_idx = (m_base + m) * Cfg::kSubTilesN + nt * 2;
                    // FP8 MMAC accumulates directly in FP32 (no int32->fp32 cast needed).
                    fp32x2_t pair_val = {acc_o[acc_idx][r], acc_o[acc_idx + 1][r]};
                    pair_val = mul_f32x2(pair_val, row_alpha_v2);
                    pair_val = mul_f32x2(pair_val, col_scale[nt]);

                    const u16x2_t packed_out = pack_f32x2_to_out<OutT>(pair_val);
                    const int col = col_base + col_start + nt * 32;
                    if constexpr (UseBufferStore) {
                        const uint32_t byte_off = static_cast<uint32_t>(
                            (dst_row[m][r] * ldd + col) * static_cast<int>(sizeof(OutT)));
                        const uint32_t dword_val = __builtin_bit_cast(uint32_t, packed_out);
                        asm volatile("buffer_store_dword %0, %1, %2, 0 offen\n"
                                     :: "v"(dword_val), "v"(byte_off), "s"(output_rsrc)
                                     : "memory");
                    } else {
                        *reinterpret_cast<u16x2_t*>(
                            output + static_cast<int64_t>(dst_row[m][r]) * ldd + col) = packed_out;
                    }
                }
            }
        }
    }
}

template<bool FirstStage, bool CkSorting, typename OutT, int WavesM, bool UseBufferStore, int BlockM>
__device__ __forceinline__ void run_consumer_waves(
    const MoeWaspParams<FirstStage, CkSorting>& params,
    int consumer_id,
    int8_t* lds_base,
    int block_m_idx,
    int block_n_idx,
    int lane_id) {
    using Cfg = WaspTileConfig<BlockM, WavesM>;

    const int lane_row = lane_id & 15;
    const int lane_kg  = lane_id >> 4;
    const int num_k_stages = ceil_div(params.k, Cfg::kStageK);

    const int N   = params.n;
    const int ldd = params.d_stride;
    const int block_col0 = block_n_idx * Cfg::kBlockN;
    const int32_t expert_id = __builtin_hcu_readfirstlane(params.expert_ids[block_m_idx]);
    const char* expert_b_ptr = reinterpret_cast<const char*>(params.b_ptr)
                             + static_cast<int64_t>(expert_id) * N * params.k;

    // FP32 accumulators (kSubTilesM x kSubTilesN x 4 floats)
    fp32x4_t acc_o[Cfg::kSubTilesM * Cfg::kSubTilesN] = {};
    // A register tile (16B per M subtile, reloaded each half-stage = 64 K)
    AFragmentPack a_regs[Cfg::kSubTilesM];
    // B register double buffer (2 stages x WavesM N-tiles x 64B)
    BFragmentPack b_regs[2][WavesM];

    // Precompute XOR-swizzled LDS base addresses for K-half 0 (k=0..63) & 1 (k=64..127).
    const int wave_m_idx = consumer_id / Cfg::kWavesN;
    const int wave_n_idx = consumer_id % Cfg::kWavesN;
    const int row_swz    = lane_row & 7;
    const size_t wave_a_row_off =
        static_cast<size_t>(wave_m_idx * Cfg::kWaveM + lane_row) * Cfg::kStageK;
    const uint32_t a_lds_h0 = static_cast<uint32_t>(
        reinterpret_cast<size_t>(lds_base) + wave_a_row_off + (lane_kg ^ row_swz) * 16);
    const uint32_t a_lds_h1 = static_cast<uint32_t>(
        reinterpret_cast<size_t>(lds_base) + wave_a_row_off + ((lane_kg + 4) ^ row_swz) * 16);

    auto read_a_half_from_lds = [&]<int StageOffset>(uint32_t addr) {
        if constexpr (Cfg::kSubTilesM == 16) {
            lds_read_a_x16<StageOffset>(addr, a_regs);
        } else if constexpr (Cfg::kSubTilesM == 8) {
            lds_read_a_x8<StageOffset>(addr, a_regs);
        } else {
            lds_read_a_x4<StageOffset>(addr, a_regs);
        }
    };

    // Issue all FP8 MMACs for one K-half (64 cols = two K=32 MMACs per subtile).
    // Alternating acc_o[idx] and acc_o[idx+1] across M subtiles keeps >= 8-16
    // independent accumulation chains to fully hide 16.4-cycle MMAC RAW latency.
    auto compute_mmac_half = [&]<int BufIdx>(int k_half) {
        const int b_base = k_half * 4;
#pragma unroll
        for (int m = 0; m < Cfg::kSubTilesM; ++m) {
#pragma unroll
            for (int nt = 0; nt < WavesM; ++nt) {
                const int acc = m * Cfg::kSubTilesN + nt * 2;
                acc_o[acc]     = mmac_fp8_16x16x32(b_regs[BufIdx][nt].k_frag[b_base + 0], a_regs[m].k_frag[0], acc_o[acc]);
                acc_o[acc]     = mmac_fp8_16x16x32(b_regs[BufIdx][nt].k_frag[b_base + 1], a_regs[m].k_frag[1], acc_o[acc]);
                acc_o[acc + 1] = mmac_fp8_16x16x32(b_regs[BufIdx][nt].k_frag[b_base + 2], a_regs[m].k_frag[0], acc_o[acc + 1]);
                acc_o[acc + 1] = mmac_fp8_16x16x32(b_regs[BufIdx][nt].k_frag[b_base + 3], a_regs[m].k_frag[1], acc_o[acc + 1]);
            }
        }
    };

    // Marlin pair32 B descriptor: fixed per-lane voffset + uniform scalar K-stride.
    buffer_rsrc_t b_rsrc = make_buffer_rsrc<false>(expert_b_ptr, 0, 0x80000000u);
    b_rsrc[1] += 0x40800000;
    const int n0 = block_col0 + wave_n_idx * Cfg::kWaveN + lane_row * 2;
    const int b_lane_voff = (((n0 / 16) * 4 + lane_kg) * 16 + (n0 % 16)) * 16;

    auto prefetch_b_stage = [&]<int BufIdx>(int stage_id) {
        const int soff_h0 = stage_id * 128 * N;
        const int soff_h1 = soff_h0 + 64 * N;
#pragma unroll
        for (int nt = 0; nt < WavesM; ++nt) {
            const int voff_p0 = b_lane_voff + nt * 2048;
            load_b_pair32_tile_to_reg(
                b_rsrc,
                b_regs[BufIdx][nt].raw_b128[0], b_regs[BufIdx][nt].raw_b128[1],
                b_regs[BufIdx][nt].raw_b128[2], b_regs[BufIdx][nt].raw_b128[3],
                voff_p0, voff_p0 + 16,
                soff_h0, soff_h1);
        }
    };

    // Phase-A consumer (Group C):
    //   Interval 1: ds_read(h0) -> wait -> MMAC(h0) -> barrier
    //   Interval 2: ds_read(h1) + prefetch_B(next) -> wait -> MMAC(h1) -> barrier
    auto run_phase_a_stage = [&]<int CurStage>(int k_stage) {
        constexpr int NextBuf     = CurStage ^ 1;
        constexpr int StageOffset = CurStage * static_cast<int>(Cfg::kAStageBytes);

        read_a_half_from_lds.template operator()<StageOffset>(a_lds_h0);
        wait_lds<0>();
        wait_vmem<0>();
        compute_mmac_half.template operator()<CurStage>(0);
        sync_all_waves();

        read_a_half_from_lds.template operator()<StageOffset>(a_lds_h1);
        if (k_stage + 1 < num_k_stages) {
            prefetch_b_stage.template operator()<NextBuf>(k_stage + 1);
        }
        wait_lds<0>();
        compute_mmac_half.template operator()<CurStage>(1);
        sync_all_waves();
    };

    // Phase-B consumer (Group C', shifted by half a stage relative to Phase-A):
    //   Interval 1: [wait -> MMAC(prev h1)] -> ds_read(h0) -> barrier
    //   Interval 2: wait -> MMAC(h0) -> ds_read(h1) + prefetch_B(next) -> barrier
    auto run_phase_b_stage = [&]<int CurStage, bool IsFirst>(int k_stage) {
        constexpr int PrevOrNextBuf = CurStage ^ 1;
        constexpr int StageOffset   = CurStage * static_cast<int>(Cfg::kAStageBytes);

        if constexpr (!IsFirst) {
            wait_lds<0>();
            compute_mmac_half.template operator()<PrevOrNextBuf>(1);
        }
        read_a_half_from_lds.template operator()<StageOffset>(a_lds_h0);
        sync_all_waves();

        wait_lds<0>();
        wait_vmem<0>();
        compute_mmac_half.template operator()<CurStage>(0);

        read_a_half_from_lds.template operator()<StageOffset>(a_lds_h1);
        if (k_stage + 1 < num_k_stages) {
            prefetch_b_stage.template operator()<PrevOrNextBuf>(k_stage + 1);
        }
        sync_all_waves();
    };

    // Prologue: prefetch B stage 0 while Producer loads A stage 0 into LDS.
    prefetch_b_stage.template operator()<0>(0);
    sync_all_waves();
    wait_vmem<0>();
    sync_all_waves();

    // Assign half of the consumers on each SIMD to Phase-A and half to Phase-B.
    const bool is_phase_b = (WavesM == 1) ? (consumer_id >= 4) : ((consumer_id & 1) != 0);

    if (!is_phase_b) {
#pragma unroll 1
        for (int k = 0; k < num_k_stages; k += 2) {
            run_phase_a_stage.template operator()<0>(k);
            if (k + 1 < num_k_stages) {
                run_phase_a_stage.template operator()<1>(k + 1);
            }
        }
    } else {
        // Keep odd/even K-stage loops in separate CFG paths so LLVM sees exact
        // static double-buffer liveness (247 VGPRs, 0 spills for BM=256 WavesM=1).
        if ((num_k_stages & 1) != 0) {
            run_phase_b_stage.template operator()<0, true>(0);
#pragma unroll 1
            for (int k = 1; k < num_k_stages - 1; k += 2) {
                run_phase_b_stage.template operator()<1, false>(k);
                run_phase_b_stage.template operator()<0, false>(k + 1);
            }
            wait_lds<0>();
            compute_mmac_half.template operator()<0>(1);
        } else {
            run_phase_b_stage.template operator()<0, true>(0);
#pragma unroll 1
            for (int k = 1; k < num_k_stages - 1; k += 2) {
                run_phase_b_stage.template operator()<1, false>(k);
                run_phase_b_stage.template operator()<0, false>(k + 1);
            }
            run_phase_b_stage.template operator()<1, false>(num_k_stages - 1);
            wait_lds<0>();
            compute_mmac_half.template operator()<1>(1);
        }
    }

    // Wait for Producer to finish publishing epilogue scales & routes in LDS.
    const uint32_t epilogue_lds_base =
        static_cast<uint32_t>((num_k_stages & 1) * static_cast<int>(Cfg::kAStageBytes));
    sync_all_waves();

    writeback_epilogue<OutT, WavesM, UseBufferStore, BlockM>(
        reinterpret_cast<OutT*>(params.d_ptr),
        ldd,
        block_col0,
        consumer_id,
        threadIdx.x & 63,
        acc_o,
        reinterpret_cast<const float*>(lds_base + epilogue_lds_base),
        params.alpha);
}

// ============================================================================
// 6. Kernel Entry & Host Launcher
// ============================================================================

template<bool FirstStage, bool CkSorting, typename OutT, int WavesM, bool UseBufferStore, int BlockM>
__global__ __launch_bounds__(WaspTileConfig<BlockM>::kBlockThreads, 1)
void moe_w8a8_fp8_wasp_kernel(MoeWaspParams<FirstStage, CkSorting> params) {
    using Cfg = WaspTileConfig<BlockM, WavesM>;
    // 2D L2 block swizzle helps BM=128 (where per-CU B reuse is 128x), whereas
    // BM=256 already has 256x per-CU B reuse and benefits from natural A L2 locality.
    int block_m_idx = static_cast<int>(blockIdx.y);
    int block_n_idx = static_cast<int>(blockIdx.x);
    if constexpr (BlockM <= 128) {
        constexpr int kGroupM = 4;
        const int num_m       = static_cast<int>(gridDim.y);
        const int num_n       = static_cast<int>(gridDim.x);
        const int linear_id   = block_m_idx * num_n + block_n_idx;
        const int group_size  = kGroupM * num_n;
        const int group_id    = linear_id / group_size;
        const int first_m     = group_id * kGroupM;
        const int cur_group_m = (first_m + kGroupM <= num_m) ? kGroupM : (num_m - first_m);
        const int in_group    = linear_id - group_id * group_size;
        block_m_idx = first_m + (in_group % cur_group_m);
        block_n_idx = in_group / cur_group_m;
    }
    const int sorted_row0 = block_m_idx * BlockM;

    // Block-uniform early exits MUST precede all producer/consumer barriers.
    if (sorted_row0 >= params.num_tokens_post_pad[0]) {
        return;
    }
    if (params.expert_ids[block_m_idx] < 0) {
        // Remote EP experts still own their output slots; zero-fill them.
        auto* output = reinterpret_cast<OutT*>(params.d_ptr);
        for (int i = threadIdx.x * 4; i < BlockM * Cfg::kBlockN; i += Cfg::kBlockThreads * 4) {
            const int route = resolve_routed_row(params, sorted_row0 + i / Cfg::kBlockN);
            if (route >= 0) {
                const int64_t offset = static_cast<int64_t>(route) * params.d_stride
                                     + block_n_idx * Cfg::kBlockN + (i % Cfg::kBlockN);
                *reinterpret_cast<uint64_t*>(output + offset) = 0;
            }
        }
        return;
    }

    const int wave_id = __builtin_hcu_readfirstlane(threadIdx.x / 64);
    const int lane_id = threadIdx.x & 63;

    extern __shared__ int8_t smem[];
    if (wave_id < Cfg::kProducerWaves) {
        run_producer_waves<FirstStage, CkSorting, BlockM>(
            params, wave_id, block_m_idx, block_n_idx, lane_id);
    } else {
        const int phys_consumer = wave_id - Cfg::kProducerWaves;
        const int consumer_id = (WavesM == 1)
            ? phys_consumer
            : ((phys_consumer % 4) * 2 + (phys_consumer / 4));
        run_consumer_waves<FirstStage, CkSorting, OutT, WavesM, UseBufferStore, BlockM>(
            params, consumer_id, smem, block_m_idx, block_n_idx, lane_id);
    }
}

} // namespace moe_c_w8a8_fp8_wasp

#include "moe_w8a8_fp8_ares_prefill.h"

template<bool FirstStage, bool CkSorting, typename OutT, int WavesM, int BlockM>
void launch_moe_w8a8_fp8_wasp(const GemmParams<char, OutT>& p) {
    using namespace moe_c_w8a8_fp8_wasp;
    using Cfg = WaspTileConfig<BlockM, WavesM>;

    TORCH_CHECK((std::is_same_v<OutT, bhalf_t> || std::is_same_v<OutT, __half>),
                "W8A8 FP8 WASP requires BF16 or FP16 output");
    TORCH_CHECK(!p.tensorwise_scale && p.is_marlin,
                "W8A8 FP8 WASP requires per-token/per-channel Marlin FP8 weights");
    TORCH_CHECK(p.size_n > 0 && p.size_n % 256 == 0 &&
                p.size_k >= 128 && p.size_k % 128 == 0,
                "W8A8 FP8 WASP requires N % 256 == 0 and K % 128 == 0");
    TORCH_CHECK(p.real_size_k == p.size_k && p.stride_asm == 1 &&
                p.stride_bsn == 1 && p.stride_bse == p.size_n,
                "W8A8 FP8 WASP requires contiguous input and channel scales");
    TORCH_CHECK(p.real_topk > 0 && (FirstStage || p.size_m % p.real_topk == 0),
                "invalid W8A8 FP8 WASP topk or routed input rows");
    if constexpr (CkSorting) {
        TORCH_CHECK(p.real_topk < 256,
                    "CK sorting requires topk < 256 for its 8-bit slot encoding");
    }
    TORCH_CHECK(FirstStage || p.topk_weights,
                "W8A8 FP8 WASP GEMM2 requires topk weights");
    TORCH_CHECK(static_cast<uint64_t>(p.size_m) * p.size_k < 0x80000000ull,
                "W8A8 FP8 WASP input exceeds the 2 GiB buffer addressing range");
    TORCH_CHECK(static_cast<uint64_t>(p.size_n) * p.size_k < 0x80000000ull,
                "W8A8 FP8 WASP expert weights exceed the 2 GiB buffer addressing range");
    if (p.size_m == 0 || p.sorted_token_lens == 0) return;

    MoeWaspParams<FirstStage, CkSorting> params{};
    params.a_ptr               = p.ptr_A;
    params.b_ptr               = p.ptr_B0;
    params.d_ptr               = p.ptr_C;
    params.scale_a_ptr         = p.ptr_A_scale;
    params.scale_b_ptr         = p.ptr_B_scale;
    params.sorted_token_ids    = p.sorted_token_ids;
    params.expert_ids          = p.expert_ids;
    params.num_tokens_post_pad = p.num_tokens_post_pad_ptr;
    params.topk_weights        = FirstStage ? nullptr : p.topk_weights;
    params.original_tokens     = FirstStage ? p.size_m : (p.size_m / p.real_topk);
    params.real_topk           = p.real_topk;
    params.m                   = p.size_m;
    params.n                   = p.size_n;
    params.k                   = p.size_k;
    params.a_stride            = p.size_k;
    params.d_stride            = p.size_n;
    params.alpha               = 1.0f;

    const dim3 grid(p.size_n / Cfg::kBlockN, (p.sorted_token_lens + BlockM - 1) / BlockM);
    const uint64_t output_rows = static_cast<uint64_t>(p.size_m) * (FirstStage ? p.real_topk : 1);
    const bool fits_buffer_store = output_rows * p.size_n * sizeof(OutT) < 0x80000000ull;

    // Generalized A-Resident NLoop fast path for GEMM2 when A + metadata LDS <= 32 KB
    // (preserves 2 blocks/CU = 16 waves/CU, zero in-loop barriers, 16B slc stores).
    if constexpr (!FirstStage && WavesM == 1 && (BlockM == 64 || BlockM == 128)) {
        const int num_m_blocks = (p.sorted_token_lens + BlockM - 1) / BlockM;
        const int n_blocks = p.size_n / kAresBlockN;
        const int ares_lds = BlockM * p.size_k + 2 * BlockM * static_cast<int>(sizeof(int32_t));
        if (ares_lds <= 32768 && n_blocks >= 2 && (n_blocks % 2 == 0)) {
            int n_iters = 2;
            if ((n_blocks % 8 == 0) && (n_blocks / 8) * num_m_blocks >= 288)
                n_iters = 8;
            else if ((n_blocks % 4 == 0) && (n_blocks / 4) * num_m_blocks >= 288)
                n_iters = 4;
            const dim3 ares_grid(n_blocks / n_iters, num_m_blocks);
            if (fits_buffer_store) {
                hipLaunchKernelGGL(
                    (moe_w8a8_fp8_ares_gemm2_kernel<CkSorting, OutT, true, BlockM>),
                    ares_grid, dim3(kAresThreads), ares_lds,
                    at::cuda::getCurrentHIPStream(), params, n_iters);
            } else {
                hipLaunchKernelGGL(
                    (moe_w8a8_fp8_ares_gemm2_kernel<CkSorting, OutT, false, BlockM>),
                    ares_grid, dim3(kAresThreads), ares_lds,
                    at::cuda::getCurrentHIPStream(), params, n_iters);
            }
            return;
        }
    }

    if (fits_buffer_store) {
        hipLaunchKernelGGL(
            (moe_w8a8_fp8_wasp_kernel<FirstStage, CkSorting, OutT, WavesM, true, BlockM>),
            grid, dim3(Cfg::kBlockThreads), Cfg::kSharedMemBytes,
            at::cuda::getCurrentHIPStream(), params);
    } else {
        hipLaunchKernelGGL(
            (moe_w8a8_fp8_wasp_kernel<FirstStage, CkSorting, OutT, WavesM, false, BlockM>),
            grid, dim3(Cfg::kBlockThreads), Cfg::kSharedMemBytes,
            at::cuda::getCurrentHIPStream(), params);
    }
}
