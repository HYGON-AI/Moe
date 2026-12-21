// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
// High-MFU WINT4A8 MoE prefill kernels (family=4, BN=512, BK=128) for gfx936/gfx938:
//  - profile 301: BK128 Rolling (BM128 or BM256 sub-128, 8 waves x 2 blocks/CU, 190 VGPRs, 0 spill)
//  - profile 401/402: BM256xBN512xBK128 (16 waves x 1 block/CU, hoisted A-load, optional B slc, 191 VGPRs, 0 spill)
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <cstdint>
#include <type_traits>

namespace moe_c_w4a8_wasp {

using bhalf_t   = __hip_bfloat16;
using vec8_int8 = __attribute__((__vector_size__(8 * sizeof(int8_t)))) int8_t;
using vec4_int  = __attribute__((__vector_size__(4 * sizeof(int32_t)))) int32_t;
typedef int32_t dword2_t __attribute__((ext_vector_type(2)));
typedef int32_t dword4_t __attribute__((ext_vector_type(4)));
typedef int32_t buffer_rsrc_t __attribute__((ext_vector_type(4)));

template <typename OutT>
struct W4A8WaspParams {
    const int8_t* __restrict__ a_ptr;
    const int8_t* __restrict__ b_ptr;
    OutT* __restrict__ d_ptr;
    const float* __restrict__ scale_a_ptr;
    const float* __restrict__ scale_b_ptr;
    const float* __restrict__ topk_weights_ptr;
    const int32_t* __restrict__ sorted_token_ids;
    const int32_t* __restrict__ expert_ids;
    const int32_t* __restrict__ num_tokens_post_pad;
    uint32_t num_a_rows;
    uint32_t num_valid_tokens;
    uint32_t sorted_token_lens;
    uint32_t n;
    uint32_t k;
    uint32_t top_k;
    int32_t top_k_shift;
};

__device__ __forceinline__ vec4_int mmac_4interleave_i8(
    const vec8_int8& v1, const vec8_int8& v2, const vec4_int& v3) {
    return __builtin_hcu_mmac_i32_16x16x32_i8(v1, v2, v3);
}

template <typename OutT>
__device__ __forceinline__ uint32_t pack_f32x2(float a, float b) {
    if constexpr (std::is_same_v<OutT, bhalf_t>) {
        uint32_t ua, ub;
        __builtin_memcpy(&ua, &a, sizeof(uint32_t));
        __builtin_memcpy(&ub, &b, sizeof(uint32_t));
        ua += 0x7fffu + ((ua >> 16) & 1u);
        ub += 0x7fffu + ((ub >> 16) & 1u);
        return (ua >> 16) | (ub & 0xffff0000u);
    } else {
        __half2 h2 = __floats2half2_rn(a, b);
        uint32_t u;
        __builtin_memcpy(&u, &h2, sizeof(uint32_t));
        return u;
    }
}

__device__ __forceinline__ buffer_rsrc_t make_buffer_rsrc(const void* ptr, uint32_t size_bytes) {
    buffer_rsrc_t r;
    uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    r[0] = static_cast<int32_t>(addr & 0xffffffffu);
    r[1] = static_cast<int32_t>(addr >> 32);
    r[2] = static_cast<int32_t>(size_bytes);
    r[3] = 0x00020000;
    return r;
}

__device__ __forceinline__ void barrier() {
    __builtin_hcu_sched_barrier(0);
    asm volatile("s_barrier\n");
    __builtin_hcu_sched_barrier(0);
}

template <bool FirstStage>
__device__ __forceinline__ uint32_t a_row_from_slot(
    uint32_t tok_slot, uint32_t top_k, int32_t top_k_shift) {
    if constexpr (!FirstStage) return tok_slot;
    return top_k_shift >= 0 ? (tok_slot >> top_k_shift) : (tok_slot / top_k);
}

template <typename OutT, int BlockM, int BlockN, int NumThreads>
__device__ __forceinline__ void zero_remote_expert_tile(
    const W4A8WaspParams<OutT>& p, int bx, int by) {
    constexpr int kVecCols = BlockN / 8;
    const uint32_t base = static_cast<uint32_t>(by) * BlockM;
    const uint32_t col_start = static_cast<uint32_t>(bx) * BlockN;
    const dword4_t zero_vec = {0, 0, 0, 0};
    for (int idx = threadIdx.x; idx < BlockM * kVecCols; idx += NumThreads) {
        const uint32_t sorted_row = base + static_cast<uint32_t>(idx / kVecCols);
        if (sorted_row >= p.sorted_token_lens) continue;
        const int32_t tok_slot = p.sorted_token_ids[sorted_row];
        if (tok_slot < 0 || static_cast<uint32_t>(tok_slot) >= p.num_valid_tokens) continue;
        const uint32_t n_local = static_cast<uint32_t>(idx % kVecCols) * 8u;
        *reinterpret_cast<dword4_t*>(
            p.d_ptr + static_cast<uint64_t>(tok_slot) * p.n + col_start + n_local) = zero_vec;
    }
}

// Shared wave-private 1 KB LDS transpose + 16B coalesced store epilogue (64 cols/wave)
template <bool FirstStage, int MT, typename OutT>
__device__ __forceinline__ void store_epilogue_bn64(
    const W4A8WaspParams<OutT>& p, const vec4_int (&acc)[MT][4], int8_t* smem,
    int wave_id, uint32_t m_base, uint32_t wave_col, uint32_t row, uint32_t cg, int expert) {
    const float* sa = p.scale_a_ptr;
    const float* sb = p.scale_b_ptr + static_cast<int64_t>(expert) * p.n;
    const uint32_t col_base = wave_col + cg * 8u;
    const buffer_rsrc_t dr = make_buffer_rsrc(p.d_ptr, 0xffffffffu);
    const bool use_buf_store = __builtin_hcu_readfirstlane(
        static_cast<uint64_t>(p.num_valid_tokens) * p.n * 2ull < 0x80000000ull ? 1 : 0) != 0;
    const uint32_t lds_ep_base = static_cast<uint32_t>(reinterpret_cast<size_t>(smem))
                                 + __builtin_hcu_readfirstlane(static_cast<uint32_t>(wave_id * 1024));
    const uint32_t lds_ep_wr = lds_ep_base + (row * 16u + cg) * 4u;
    const uint32_t lds_ep_rd = lds_ep_base + (row * 16u + cg * 4u) * 4u;

#pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
        float bs[8];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            bs[2 * r]     = sb[wave_col + nh * 32u + r * 8u + cg * 2u];
            bs[2 * r + 1] = sb[wave_col + nh * 32u + r * 8u + cg * 2u + 1u];
        }
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const uint32_t srow = m_base + static_cast<uint32_t>(mi * 16) + row;
            int32_t tok = -1;
            if (srow < p.sorted_token_lens) tok = p.sorted_token_ids[srow];
            const bool valid = (tok >= 0) && (static_cast<uint32_t>(tok) < p.num_valid_tokens);
            float as = 0.0f;
            if (valid) {
                as = sa[a_row_from_slot<FirstStage>(static_cast<uint32_t>(tok), p.top_k, p.top_k_shift)];
                if constexpr (!FirstStage) as *= p.topk_weights_ptr[tok];
            }
            uint32_t p0 = pack_f32x2<OutT>(float(acc[mi][nh * 2][0]) * as * bs[0], float(acc[mi][nh * 2 + 1][0]) * as * bs[1]);
            uint32_t p1 = pack_f32x2<OutT>(float(acc[mi][nh * 2][1]) * as * bs[2], float(acc[mi][nh * 2 + 1][1]) * as * bs[3]);
            uint32_t p2 = pack_f32x2<OutT>(float(acc[mi][nh * 2][2]) * as * bs[4], float(acc[mi][nh * 2 + 1][2]) * as * bs[5]);
            uint32_t p3 = pack_f32x2<OutT>(float(acc[mi][nh * 2][3]) * as * bs[6], float(acc[mi][nh * 2 + 1][3]) * as * bs[7]);
            asm volatile(
                "ds_write_b32 %4, %0 offset:0\n\t"
                "ds_write_b32 %4, %1 offset:16\n\t"
                "ds_write_b32 %4, %2 offset:32\n\t"
                "ds_write_b32 %4, %3 offset:48\n\t"
                "s_waitcnt lgkmcnt(0)\n"
                :: "v"(p0), "v"(p1), "v"(p2), "v"(p3), "v"(lds_ep_wr) : "memory");
            dword4_t out_vec;
            asm volatile("ds_read_b128 %0, %1 offset:0\n\ts_waitcnt lgkmcnt(0)\n"
                         : "=&v"(out_vec) : "v"(lds_ep_rd) : "memory");
            if (valid) {
                if (use_buf_store) {
                    const uint32_t boff = static_cast<uint32_t>(
                        (static_cast<uint64_t>(tok) * p.n + col_base + nh * 32u) * 2ull);
                    asm volatile("buffer_store_dwordx4 %0, %1, %2, 0 offen slc\n"
                                 :: "v"(out_vec), "v"(boff), "s"(dr) : "memory");
                } else {
                    *reinterpret_cast<dword4_t*>(
                        p.d_ptr + static_cast<uint64_t>(tok) * p.n + col_base + nh * 32u) = out_vec;
                }
            }
        }
    }
}

// ============================================================================
// Kernel 1 (profile 301): BK128 Rolling (BM128 or BM256 sub-128, 8w x 2 blk/CU)
// ============================================================================
template <bool FirstStage, int M_TILES, typename OutT>
__device__ __forceinline__ void compute_tile_bk128(
    const W4A8WaspParams<OutT>& p, int bx, int by, int expert) {
    const int tid = threadIdx.x;
    const int wave = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const uint32_t base = __builtin_hcu_readfirstlane(static_cast<uint32_t>(by) * 128u);

    extern __shared__ int8_t smem[];
    const uint32_t lds_base = static_cast<uint32_t>(reinterpret_cast<size_t>(smem));
    const uint32_t read_a_base = lds_base + static_cast<uint32_t>((lane & 15) * 64 + (((lane >> 4) ^ (lane & 3)) * 16));

    const buffer_rsrc_t ar = make_buffer_rsrc(p.a_ptr, p.num_a_rows * p.k);
    uint32_t av = 0x80000000u;
    if (wave < M_TILES) {
        const uint32_t srow = base + static_cast<uint32_t>(wave * 16 + (lane >> 2));
        if (srow < p.sorted_token_lens) {
            const int32_t tok = p.sorted_token_ids[srow];
            if (tok >= 0 && static_cast<uint32_t>(tok) < p.num_valid_tokens) {
                av = a_row_from_slot<FirstStage>(static_cast<uint32_t>(tok), p.top_k, p.top_k_shift) * p.k
                     + static_cast<uint32_t>(((tid & 3) ^ ((tid >> 2) & 3)) << 4);
            }
        }
    }

    const char* be = reinterpret_cast<const char*>(p.b_ptr) + static_cast<int64_t>(expert) * p.n * p.k / 2;
    const buffer_rsrc_t br = make_buffer_rsrc(be, 0x80000000u);
    const uint32_t n32 = p.n >> 5;
    const uint32_t b_lane = static_cast<uint32_t>((lane >> 4) * 256 + (lane & 15) * 16);

    vec4_int acc[M_TILES][4];
    dword4_t packed[2][2];
    union Reg8 { dword2_t d2; vec8_int8 i8; } bd[2];
    union Reg16 { dword4_t d4; vec8_int8 i8[2]; } a[M_TILES];

    auto load_a = [&](int stage) {
        if (wave < M_TILES) {
            const uint32_t m0_0 = static_cast<uint32_t>((stage & 1) * 16384 + wave * 1024);
            const uint32_t m0_1 = m0_0 + 8192u;
            const uint32_t off0 = static_cast<uint32_t>(stage * 128);
            const uint32_t off1 = off0 + 64u;
            asm volatile(
                "s_mov_b32 m0, %1\n\t"
                "buffer_load_dwordx4 %0, %3, %4 offen lds\n\t"
                "s_mov_b32 m0, %2\n\t"
                "buffer_load_dwordx4 %0, %3, %5 offen lds\n"
                :: "v"(av), "s"(m0_0), "s"(m0_1), "s"(ar), "s"(off0), "s"(off1)
                : "memory");
        }
        __builtin_hcu_sched_barrier(0);
    };

    auto load_b_half = [&]<int BUF>(int k64) {
        const uint32_t soff = __builtin_hcu_readfirstlane(
            static_cast<uint32_t>((static_cast<uint32_t>(k64) * n32 + static_cast<uint32_t>(bx * 16 + wave * 2)) * 1024u));
        auto* r = packed[BUF];
        asm volatile(
            "buffer_load_dwordx4 %0, %2, %3, %4 offen offset:0\n\t"
            "buffer_load_dwordx4 %1, %2, %3, %4 offen offset:1024\n"
            : "=&v"(r[0]), "=&v"(r[1])
            : "v"(b_lane), "s"(br), "s"(soff) : "memory");
        __builtin_hcu_sched_barrier(0);
    };

    auto wait_b = [&]<int BUF>() {
        auto* r = packed[BUF];
        asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(r[0]), "+v"(r[1]) :: "memory");
        __builtin_hcu_sched_barrier(0);
    };

    auto read_a = [&]<int BUF, int HALF>() {
        const uint32_t off = read_a_base + static_cast<uint32_t>(BUF * 16384 + HALF * 8192);
        auto* r = a;
#pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            asm volatile("ds_read_b128 %0, %1 offset:%c2\n"
                         : "=&v"(r[mi].d4) : "v"(off), "n"(mi * 1024) : "memory");
        }
    };

    auto decode_nt = [&]<int BUF, int NG, int NT>() {
        union Pair { uint64_t q; uint32_t d[2]; } src, shift;
        src.d[0] = static_cast<uint32_t>(packed[BUF][NG][NT * 2]);
        src.d[1] = static_cast<uint32_t>(packed[BUF][NG][NT * 2 + 1]);
        asm volatile("v_lshlrev_b64 %0,4,%1\n" : "=v"(shift.q) : "v"(src.q));
        bd[0].d2 = {static_cast<int32_t>(src.d[0] & 0xf0f0f0f0u), static_cast<int32_t>(shift.d[0] & 0xf0f0f0f0u)};
        bd[1].d2 = {static_cast<int32_t>(src.d[1] & 0xf0f0f0f0u), static_cast<int32_t>(shift.d[1] & 0xf0f0f0f0u)};
    };

    constexpr int HALF_M = (M_TILES + 1) / 2;
    auto mma_nt = [&]<int NG, int NT, int G, bool FIRST>() {
        constexpr int m_start = G * HALF_M;
        constexpr int m_end = (G == 0) ? HALF_M : M_TILES;
#pragma unroll
        for (int mi = m_start; mi < m_end; ++mi) {
            if constexpr (FIRST) {
                vec4_int zero = {};
                auto* c = acc; auto* ar_r = a; auto* br_r = bd;
                asm volatile("v_mmac_i32_16x16x32_i8 %0,%1,%2,%3\n"
                             : "=&v"(c[mi][NG * 2 + NT])
                             : "v"(ar_r[mi].i8[0]), "v"(br_r[0].i8), "v"(zero));
            } else {
                acc[mi][NG * 2 + NT] = mmac_4interleave_i8(a[mi].i8[0], bd[0].i8, acc[mi][NG * 2 + NT]);
            }
            acc[mi][NG * 2 + NT] = mmac_4interleave_i8(a[mi].i8[1], bd[1].i8, acc[mi][NG * 2 + NT]);
        }
    };

    const int stages = static_cast<int>(p.k >> 7);
    load_a(0);
    load_b_half.template operator()<0>(0);
    wait_b.template operator()<0>();
    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
    barrier();

    auto step = [&]<int CUR, bool FIRST>(int stage) {
        read_a.template operator()<CUR, 0>();
        wait_b.template operator()<0>();
        decode_nt.template operator()<0, 0, 0>();
        load_b_half.template operator()<1>(stage * 2 + 1);
        asm volatile("s_waitcnt lgkmcnt(%0)\n" :: "n"(M_TILES - HALF_M) : "memory");
        __builtin_hcu_sched_barrier(0);
        mma_nt.template operator()<0, 0, 0, FIRST>();
        if constexpr (M_TILES > HALF_M) {
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
            __builtin_hcu_sched_barrier(0);
            mma_nt.template operator()<0, 0, 1, FIRST>();
        }
        decode_nt.template operator()<0, 0, 1>();
        mma_nt.template operator()<0, 1, 0, FIRST>();
        if constexpr (M_TILES > HALF_M) mma_nt.template operator()<0, 1, 1, FIRST>();
        decode_nt.template operator()<0, 1, 0>();
        mma_nt.template operator()<1, 0, 0, FIRST>();
        if constexpr (M_TILES > HALF_M) mma_nt.template operator()<1, 0, 1, FIRST>();
        decode_nt.template operator()<0, 1, 1>();
        mma_nt.template operator()<1, 1, 0, FIRST>();
        if constexpr (M_TILES > HALF_M) mma_nt.template operator()<1, 1, 1, FIRST>();

        read_a.template operator()<CUR, 1>();
        wait_b.template operator()<1>();
        decode_nt.template operator()<1, 0, 0>();
        if (stage + 1 < stages) {
            load_a(stage + 1);
            load_b_half.template operator()<0>((stage + 1) * 2);
        }
        asm volatile("s_waitcnt lgkmcnt(%0)\n" :: "n"(M_TILES - HALF_M) : "memory");
        __builtin_hcu_sched_barrier(0);
        mma_nt.template operator()<0, 0, 0, false>();
        if constexpr (M_TILES > HALF_M) {
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
            __builtin_hcu_sched_barrier(0);
            mma_nt.template operator()<0, 0, 1, false>();
        }
        decode_nt.template operator()<1, 0, 1>();
        mma_nt.template operator()<0, 1, 0, false>();
        if constexpr (M_TILES > HALF_M) mma_nt.template operator()<0, 1, 1, false>();
        decode_nt.template operator()<1, 1, 0>();
        mma_nt.template operator()<1, 0, 0, false>();
        if constexpr (M_TILES > HALF_M) mma_nt.template operator()<1, 0, 1, false>();
        decode_nt.template operator()<1, 1, 1>();
        mma_nt.template operator()<1, 1, 0, false>();
        if constexpr (M_TILES > HALF_M) mma_nt.template operator()<1, 1, 1, false>();

        if (stage + 1 < stages) {
            asm volatile("s_waitcnt vmcnt(2) lgkmcnt(0)\n" ::: "memory");
            __builtin_hcu_sched_barrier(0);
        }
        barrier();
    };

    step.template operator()<0, true>(0);
#pragma unroll 1
    for (int k = 1; k < stages; k += 2) {
        step.template operator()<1, false>(k);
        if (k + 1 < stages) step.template operator()<0, false>(k + 1);
    }

    __builtin_hcu_sched_barrier(0);
    const uint32_t wave_col = __builtin_hcu_readfirstlane(static_cast<uint32_t>(bx * 512 + wave * 64));
    store_epilogue_bn64<FirstStage, M_TILES, OutT>(
        p, acc, smem, wave, base, wave_col, (b_lane >> 4) & 15u, b_lane >> 8, expert);
}

template <bool FirstStage, int AlignBM, typename OutT>
__global__ __launch_bounds__(512, 2) __attribute__((amdgpu_waves_per_eu(4, 4)))
void w4a8_bk128_bn512_moe_kernel(W4A8WaspParams<OutT> p) {
    static_assert(AlignBM == 128 || AlignBM == 256);
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const uint32_t base = static_cast<uint32_t>(by) * 128u;
    if (base >= static_cast<uint32_t>(__builtin_hcu_readfirstlane(p.num_tokens_post_pad[0]))) return;

    const int expert = __builtin_hcu_readfirstlane(p.expert_ids[AlignBM == 256 ? (by >> 1) : by]);
    if (expert < 0) {
        zero_remote_expert_tile<OutT, 128, 512, 512>(p, bx, by);
        return;
    }

    auto has_row = [&](uint32_t off) -> bool {
        const uint32_t idx = base + off;
        if (idx >= p.sorted_token_lens) return false;
        const int32_t tok = __builtin_hcu_readfirstlane(p.sorted_token_ids[idx]);
        return tok >= 0 && static_cast<uint32_t>(tok) < p.num_valid_tokens;
    };

    if constexpr (AlignBM == 256) {
        if (!has_row(0u)) return;
    }

    if (has_row(64u)) {
        if (has_row(96u)) {
            if (has_row(112u)) compute_tile_bk128<FirstStage, 8, OutT>(p, bx, by, expert);
            else               compute_tile_bk128<FirstStage, 7, OutT>(p, bx, by, expert);
        } else {
            if (has_row(80u))  compute_tile_bk128<FirstStage, 6, OutT>(p, bx, by, expert);
            else               compute_tile_bk128<FirstStage, 5, OutT>(p, bx, by, expert);
        }
    } else {
        if (has_row(32u)) {
            if (has_row(48u))  compute_tile_bk128<FirstStage, 4, OutT>(p, bx, by, expert);
            else               compute_tile_bk128<FirstStage, 3, OutT>(p, bx, by, expert);
        } else {
            if (has_row(16u))  compute_tile_bk128<FirstStage, 2, OutT>(p, bx, by, expert);
            else               compute_tile_bk128<FirstStage, 1, OutT>(p, bx, by, expert);
        }
    }
}

// ============================================================================
// Kernel 2 (profile 401/402): BM256 x BN512 x BK128 (16w x 1 blk/CU, 64KB LDS)
//   - B_SLC=false (401): standard L2 B-caching (best at 8K-16K)
//   - B_SLC=true  (402): streaming L2 bypass for B to keep A hot (best at 1K-6K)
// ============================================================================
template <bool FirstStage, bool B_SLC, int M_TILES_TOT, typename OutT>
__device__ __forceinline__ void compute_tile_bm256_bn512(
    const W4A8WaspParams<OutT>& p, int bx, int by, int expert) {
    constexpr int HALF_STAGE = 16384; // 256 * 64
    constexpr int FULL_STAGE = 32768; // 256 * 128

    const int tid = threadIdx.x;
    const int wave = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int wm = __builtin_hcu_readfirstlane(wave >> 3);
    const int wn = __builtin_hcu_readfirstlane(wave & 7);
    const uint32_t base = __builtin_hcu_readfirstlane(static_cast<uint32_t>(by) * 256u);

    constexpr int W0_TILES = M_TILES_TOT >= 8 ? 8 : M_TILES_TOT;
    constexpr int W1_TILES = M_TILES_TOT > 8 ? (M_TILES_TOT - 8) : 0;

    extern __shared__ int8_t smem[];
    const uint32_t read_a_base = static_cast<uint32_t>(reinterpret_cast<size_t>(smem))
                                 + static_cast<uint32_t>(wm * 8192)
                                 + static_cast<uint32_t>((lane & 15) * 64 + (((lane >> 4) ^ (lane & 3)) * 16));

    const buffer_rsrc_t ar = make_buffer_rsrc(p.a_ptr, p.num_a_rows * p.k);
    uint32_t av = 0x80000000u;
    if (wave < M_TILES_TOT) {
        const uint32_t srow = base + static_cast<uint32_t>(wave * 16 + (lane >> 2));
        if (srow < p.sorted_token_lens) {
            const int32_t tok = p.sorted_token_ids[srow];
            if (tok >= 0 && static_cast<uint32_t>(tok) < p.num_valid_tokens) {
                av = a_row_from_slot<FirstStage>(static_cast<uint32_t>(tok), p.top_k, p.top_k_shift) * p.k
                     + static_cast<uint32_t>(((tid & 3) ^ ((tid >> 2) & 3)) << 4);
            }
        }
    }

    const char* be = reinterpret_cast<const char*>(p.b_ptr) + static_cast<int64_t>(expert) * p.n * p.k / 2;
    const buffer_rsrc_t br = make_buffer_rsrc(be, 0x80000000u);
    const uint32_t n32 = p.n >> 5;
    const uint32_t b_lane = static_cast<uint32_t>((lane >> 4) * 256 + (lane & 15) * 16);

    auto load_a = [&]<int STAGE_BUF>(int stage) {
        if (wave < M_TILES_TOT) {
            const uint32_t m0_0 = static_cast<uint32_t>(STAGE_BUF * FULL_STAGE + wave * 1024);
            const uint32_t m0_1 = m0_0 + HALF_STAGE;
            const uint32_t off0 = static_cast<uint32_t>(stage * 128);
            const uint32_t off1 = off0 + 64u;
            asm volatile(
                "s_mov_b32 m0, %1\n\t"
                "buffer_load_dwordx4 %0, %3, %4 offen lds\n\t"
                "s_mov_b32 m0, %2\n\t"
                "buffer_load_dwordx4 %0, %3, %5 offen lds\n"
                :: "v"(av), "s"(m0_0), "s"(m0_1), "s"(ar), "s"(off0), "s"(off1)
                : "memory");
        }
        __builtin_hcu_sched_barrier(0);
    };

    const int stages = static_cast<int>(p.k >> 7);

    if (wm == 1 && W1_TILES == 0) {
        load_a.template operator()<0>(0);
        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n" ::: "memory");
        barrier();
        for (int s = 0; s < stages - 1; ++s) barrier();
        barrier();
        return;
    }

    auto run_wave = [&]<int MT>() {
        vec4_int acc[MT][4];
        dword4_t packed[2][2];
        union Reg8 { dword2_t d2; vec8_int8 i8; } bd[2];
        union Reg16 { dword4_t d4; vec8_int8 i8[2]; } a[MT];

        auto load_b_half = [&]<int BUF>(int k64) {
            const uint32_t soff = __builtin_hcu_readfirstlane(
                static_cast<uint32_t>((static_cast<uint32_t>(k64) * n32 + static_cast<uint32_t>(bx * 16 + wn * 2)) * 1024u));
            auto* r = packed[BUF];
            if constexpr (B_SLC) {
                asm volatile(
                    "buffer_load_dwordx4 %0, %2, %3, %4 offen offset:0 slc\n\t"
                    "buffer_load_dwordx4 %1, %2, %3, %4 offen offset:1024 slc\n"
                    : "=&v"(r[0]), "=&v"(r[1])
                    : "v"(b_lane), "s"(br), "s"(soff) : "memory");
            } else {
                asm volatile(
                    "buffer_load_dwordx4 %0, %2, %3, %4 offen offset:0\n\t"
                    "buffer_load_dwordx4 %1, %2, %3, %4 offen offset:1024\n"
                    : "=&v"(r[0]), "=&v"(r[1])
                    : "v"(b_lane), "s"(br), "s"(soff) : "memory");
            }
            __builtin_hcu_sched_barrier(0);
        };

        auto read_a = [&]<int BUF, int HALF>() {
            const uint32_t off = read_a_base + static_cast<uint32_t>(BUF * FULL_STAGE + HALF * HALF_STAGE);
            auto* r = a;
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                asm volatile("ds_read_b128 %0, %1 offset:%c2\n"
                             : "=&v"(r[mi].d4) : "v"(off), "n"(mi * 1024) : "memory");
            }
        };

        auto decode_nt = [&]<int BUF, int NG, int NT>() {
            union Pair { uint64_t q; uint32_t d[2]; } src, shift;
            src.d[0] = static_cast<uint32_t>(packed[BUF][NG][NT * 2]);
            src.d[1] = static_cast<uint32_t>(packed[BUF][NG][NT * 2 + 1]);
            asm volatile("v_lshlrev_b64 %0,4,%1\n" : "=v"(shift.q) : "v"(src.q));
            bd[0].d2 = {static_cast<int32_t>(src.d[0] & 0xf0f0f0f0u), static_cast<int32_t>(shift.d[0] & 0xf0f0f0f0u)};
            bd[1].d2 = {static_cast<int32_t>(src.d[1] & 0xf0f0f0f0u), static_cast<int32_t>(shift.d[1] & 0xf0f0f0f0u)};
        };

        constexpr int HALF_M = (MT + 1) / 2;
        auto mma_nt = [&]<int NG, int NT, int G, bool FIRST>() {
            constexpr int m_start = G * HALF_M;
            constexpr int m_end = (G == 0) ? HALF_M : MT;
#pragma unroll
            for (int mi = m_start; mi < m_end; ++mi) {
                if constexpr (FIRST) {
                    vec4_int zero = {};
                    auto* c = acc; auto* ar_r = a; auto* br_r = bd;
                    asm volatile("v_mmac_i32_16x16x32_i8 %0,%1,%2,%3\n"
                                 : "=&v"(c[mi][NG * 2 + NT])
                                 : "v"(ar_r[mi].i8[0]), "v"(br_r[0].i8), "v"(zero));
                } else {
                    acc[mi][NG * 2 + NT] = mmac_4interleave_i8(a[mi].i8[0], bd[0].i8, acc[mi][NG * 2 + NT]);
                }
            }
#pragma unroll
            for (int mi = m_start; mi < m_end; ++mi) {
                acc[mi][NG * 2 + NT] = mmac_4interleave_i8(a[mi].i8[1], bd[1].i8, acc[mi][NG * 2 + NT]);
            }
        };

        load_a.template operator()<0>(0);
        load_b_half.template operator()<0>(0);
        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n" ::: "memory");
        barrier();

        auto step = [&]<int CUR, bool FIRST, bool HAS_NEXT>(int stage) {
            constexpr int NXT = CUR ^ 1;
            read_a.template operator()<CUR, 0>();
            asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(packed[0][0]), "+v"(packed[0][1]) :: "memory");
            __builtin_hcu_sched_barrier(0);
            if constexpr (HAS_NEXT) load_a.template operator()<NXT>(stage + 1);
            load_b_half.template operator()<1>(stage * 2 + 1);

            decode_nt.template operator()<0, 0, 0>();
            asm volatile("s_waitcnt lgkmcnt(%0)\n" :: "n"(MT - HALF_M) : "memory");
            __builtin_hcu_sched_barrier(0);
            mma_nt.template operator()<0, 0, 0, FIRST>();
            if constexpr (MT > HALF_M) {
                asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                __builtin_hcu_sched_barrier(0);
                mma_nt.template operator()<0, 0, 1, FIRST>();
            }
            decode_nt.template operator()<0, 0, 1>();
            mma_nt.template operator()<0, 1, 0, FIRST>();
            if constexpr (MT > HALF_M) mma_nt.template operator()<0, 1, 1, FIRST>();
            decode_nt.template operator()<0, 1, 0>();
            mma_nt.template operator()<1, 0, 0, FIRST>();
            if constexpr (MT > HALF_M) mma_nt.template operator()<1, 0, 1, FIRST>();
            decode_nt.template operator()<0, 1, 1>();
            mma_nt.template operator()<1, 1, 0, FIRST>();
            if constexpr (MT > HALF_M) mma_nt.template operator()<1, 1, 1, FIRST>();

            read_a.template operator()<CUR, 1>();
            asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(packed[1][0]), "+v"(packed[1][1]) :: "memory");
            __builtin_hcu_sched_barrier(0);
            if constexpr (HAS_NEXT) load_b_half.template operator()<0>((stage + 1) * 2);

            decode_nt.template operator()<1, 0, 0>();
            asm volatile("s_waitcnt lgkmcnt(%0)\n" :: "n"(MT - HALF_M) : "memory");
            __builtin_hcu_sched_barrier(0);
            mma_nt.template operator()<0, 0, 0, false>();
            if constexpr (MT > HALF_M) {
                asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                __builtin_hcu_sched_barrier(0);
                mma_nt.template operator()<0, 0, 1, false>();
            }
            decode_nt.template operator()<1, 0, 1>();
            mma_nt.template operator()<0, 1, 0, false>();
            if constexpr (MT > HALF_M) mma_nt.template operator()<0, 1, 1, false>();
            decode_nt.template operator()<1, 1, 0>();
            mma_nt.template operator()<1, 0, 0, false>();
            if constexpr (MT > HALF_M) mma_nt.template operator()<1, 0, 1, false>();
            decode_nt.template operator()<1, 1, 1>();
            mma_nt.template operator()<1, 1, 0, false>();
            if constexpr (MT > HALF_M) mma_nt.template operator()<1, 1, 1, false>();

            if constexpr (HAS_NEXT) barrier();
        };

        step.template operator()<0, true, true>(0);
#pragma unroll 1
        for (int k = 1; k < stages - 1; k += 2) {
            step.template operator()<1, false, true>(k);
            step.template operator()<0, false, true>(k + 1);
        }
        step.template operator()<1, false, false>(stages - 1);

        barrier();
        const uint32_t wave_col = __builtin_hcu_readfirstlane(static_cast<uint32_t>(bx * 512 + wn * 64));
        const uint32_t m_base = base + __builtin_hcu_readfirstlane(static_cast<uint32_t>(wm * 128));
        store_epilogue_bn64<FirstStage, MT, OutT>(
            p, acc, smem, wave, m_base, wave_col, (b_lane >> 4) & 15u, b_lane >> 8, expert);
    };

    if (wm == 0) {
        run_wave.template operator()<W0_TILES>();
    } else if constexpr (W1_TILES > 0) {
        run_wave.template operator()<W1_TILES>();
    }
}

template <bool FirstStage, bool B_SLC, typename OutT>
__global__ __launch_bounds__(1024, 1)
void w4a8_bm256_bn512_moe_kernel(W4A8WaspParams<OutT> p) {
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const uint32_t base = static_cast<uint32_t>(by) * 256u;
    if (base >= static_cast<uint32_t>(__builtin_hcu_readfirstlane(p.num_tokens_post_pad[0]))) return;
    const int expert = __builtin_hcu_readfirstlane(p.expert_ids[by]);
    if (expert < 0) {
        zero_remote_expert_tile<OutT, 256, 512, 1024>(p, bx, by);
        return;
    }

    auto has = [&](uint32_t off) {
        const uint32_t idx = base + off;
        if (idx >= p.sorted_token_lens) return false;
        const int32_t tok = __builtin_hcu_readfirstlane(p.sorted_token_ids[idx]);
        return tok >= 0 && static_cast<uint32_t>(tok) < p.num_valid_tokens;
    };
    if (has(128u)) {
        if (has(192u)) {
            if (has(224u)) compute_tile_bm256_bn512<FirstStage, B_SLC, 16, OutT>(p, bx, by, expert);
            else           compute_tile_bm256_bn512<FirstStage, B_SLC, 14, OutT>(p, bx, by, expert);
        } else {
            if (has(160u)) compute_tile_bm256_bn512<FirstStage, B_SLC, 12, OutT>(p, bx, by, expert);
            else           compute_tile_bm256_bn512<FirstStage, B_SLC, 10, OutT>(p, bx, by, expert);
        }
    } else {
        if (has(64u))      compute_tile_bm256_bn512<FirstStage, B_SLC, 8, OutT>(p, bx, by, expert);
        else if (has(32u)) compute_tile_bm256_bn512<FirstStage, B_SLC, 4, OutT>(p, bx, by, expert);
        else               compute_tile_bm256_bn512<FirstStage, B_SLC, 2, OutT>(p, bx, by, expert);
    }
}

template <bool FirstStage, int KAlign, typename OutT>
inline W4A8WaspParams<OutT> build_and_validate_params(const GemmParams_w4a8<char, OutT>& p) {
    TORCH_CHECK(p.size_n % 512 == 0, "W4A8 family=4 requires size_n % 512 == 0, got ", p.size_n);
    TORCH_CHECK(p.size_k >= KAlign && p.size_k % KAlign == 0,
                "W4A8 family=4 requires size_k >= ", KAlign, " and % ", KAlign, " == 0, got ", p.size_k);
    TORCH_CHECK(FirstStage || p.topk_weights, "W4A8 family=4 GEMM2 requires topk_weights");
    TORCH_CHECK(static_cast<uint64_t>(p.size_m) * p.size_k < 0x80000000ull,
                "W4A8 family=4 input exceeds 2 GiB buffer addressing range");
    TORCH_CHECK(static_cast<uint64_t>(p.size_n) * p.size_k / 2 < 0x80000000ull,
                "W4A8 family=4 expert weights exceed 2 GiB buffer addressing range");

    int32_t top_k_shift = -1;
    if (p.top_k > 0 && (p.top_k & (p.top_k - 1u)) == 0u) {
        top_k_shift = 0;
        for (uint32_t v = p.top_k; v > 1u; v >>= 1u) ++top_k_shift;
    }
    return W4A8WaspParams<OutT>{
        reinterpret_cast<const int8_t*>(p.ptr_A),
        reinterpret_cast<const int8_t*>(p.ptr_B0),
        p.ptr_C,
        p.ptr_A_scale,
        p.ptr_B_scale,
        p.topk_weights,
        p.sorted_token_ids,
        p.expert_ids,
        p.num_tokens_post_pad_ptr,
        p.size_m,
        p.size_m * p.top_k,
        p.sorted_token_lens,
        p.size_n,
        p.size_k,
        p.top_k,
        top_k_shift,
    };
}

} // namespace moe_c_w4a8_wasp

template <bool FirstStage, int BlockM, typename OutT>
void launch_moe_w4a8_bk128_bn512(const GemmParams_w4a8<char, OutT>& p) {
    static_assert(BlockM == 128 || BlockM == 256);
    if (p.size_m == 0 || p.sorted_token_lens == 0) return;
    auto params = moe_c_w4a8_wasp::build_and_validate_params<FirstStage, 128, OutT>(p);
    const dim3 grid(p.size_n / 512, (p.sorted_token_lens + 127) / 128, 1);
    hipLaunchKernelGGL(
        (moe_c_w4a8_wasp::w4a8_bk128_bn512_moe_kernel<FirstStage, BlockM, OutT>),
        grid, dim3(512, 1, 1), 2u * 128u * 128u, at::cuda::getCurrentHIPStream(), params);
}

template <bool FirstStage, bool B_SLC, typename OutT>
void launch_moe_w4a8_bm256_bn512(const GemmParams_w4a8<char, OutT>& p) {
    if (p.size_m == 0 || p.sorted_token_lens == 0) return;
    auto params = moe_c_w4a8_wasp::build_and_validate_params<FirstStage, 256, OutT>(p);
    const dim3 grid(p.size_n / 512, (p.sorted_token_lens + 255) / 256, 1);
    hipLaunchKernelGGL(
        (moe_c_w4a8_wasp::w4a8_bm256_bn512_moe_kernel<FirstStage, B_SLC, OutT>),
        grid, dim3(1024, 1, 1), 2u * 256u * 128u, at::cuda::getCurrentHIPStream(), params);
}
