// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
// High-MFU WINT4A8 MoE prefill kernels for gfx936/gfx938:
//  - M3-BF (BM=64/128/192/256 x BN256 x BK64, 8 waves x 2 blocks/CU, branch-free steady-state K-loop)
//  - 4P+8C WASP (BM128 x BN512 x BK128, 4 A-producers + 8 staggered consumers, 1 block/CU)
//  - BK128 Rolling (BM128 x BN512 x BK128, 8 waves x 2 blocks/CU, rolling packed B-prefetch)
//  - BM256xBN512xBK128 (BM256 x BN512 x BK128, 16 waves x 1 block/CU, hoisted A-load + optional B slc)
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
    int32_t top_k_shift; // >= 0 if top_k is power of 2, else -1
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
    if constexpr (!FirstStage) {
        return tok_slot;
    } else {
        return top_k_shift >= 0 ? (tok_slot >> top_k_shift) : (tok_slot / top_k);
    }
}

template <typename OutT, int BlockM, int BlockN, int NumThreads>
__device__ __forceinline__ void zero_remote_expert_tile(
    const W4A8WaspParams<OutT>& p, int bx, int by) {
    constexpr int kVecCols = BlockN / 8; // 8 x 16-bit elements = 16 bytes (dword4_t)
    const uint32_t base = static_cast<uint32_t>(by) * BlockM;
    const uint32_t col_start = static_cast<uint32_t>(bx) * BlockN;
    const dword4_t zero_vec = {0, 0, 0, 0};
    for (int idx = threadIdx.x; idx < BlockM * kVecCols; idx += NumThreads) {
        const uint32_t m_local = static_cast<uint32_t>(idx / kVecCols);
        const uint32_t n_local = static_cast<uint32_t>(idx % kVecCols) * 8u;
        const uint32_t sorted_row = base + m_local;
        if (sorted_row >= p.sorted_token_lens) continue;
        const int32_t tok_slot = p.sorted_token_ids[sorted_row];
        if (tok_slot < 0 || static_cast<uint32_t>(tok_slot) >= p.num_valid_tokens) continue;
        *reinterpret_cast<dword4_t*>(
            p.d_ptr + static_cast<uint64_t>(tok_slot) * p.n + col_start + n_local) = zero_vec;
    }
}

// ============================================================================
// Kernel 1: M3-BF (BM in {64, 128, 192, 256} x BN256 x BK64, 8w x 2 blocks/CU)
// ============================================================================
template <bool FirstStage, int M_TILES, typename OutT>
__global__ __launch_bounds__(512, 2)
void w4a8_m3_bf_kernel(W4A8WaspParams<OutT> p) {
    static_assert(M_TILES == 4 || M_TILES == 8 || M_TILES == 12 || M_TILES == 16);
    constexpr int BM = M_TILES * 16;
    constexpr int STAGE_BYTES = BM * 64;
    constexpr int Q_COUNT = M_TILES / 4;

    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const uint32_t base = static_cast<uint32_t>(by) * BM;
    const uint32_t total_padded = static_cast<uint32_t>(__builtin_hcu_readfirstlane(p.num_tokens_post_pad[0]));
    if (base >= total_padded) return;

    const int expert = __builtin_hcu_readfirstlane(p.expert_ids[by]);
    if (expert < 0) {
        zero_remote_expert_tile<OutT, BM, 256, 512>(p, bx, by);
        return;
    }

    const int tid = threadIdx.x;
    const int wave = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int row = lane & 15;
    const int cg  = lane >> 4;
    const int wn  = wave;

    extern __shared__ int8_t smem[];
    const uint32_t lds_base = static_cast<uint32_t>(reinterpret_cast<size_t>(smem));
    const uint32_t lds_read_base = lds_base + static_cast<uint32_t>(row * 64 + ((cg ^ (row & 3)) * 16));

    const buffer_rsrc_t ar = make_buffer_rsrc(p.a_ptr, p.num_a_rows * p.k);
    const uint32_t k_swiz = static_cast<uint32_t>(((lane & 3) ^ ((lane >> 2) & 3)) << 4);

    uint32_t av0 = 0x80000000u, av1 = 0x80000000u;
    int t0 = -1, t1 = -1;
    if constexpr (M_TILES == 4) {
        if (wave < 4) t0 = wave;
    } else if constexpr (M_TILES == 8) {
        t0 = wave;
    } else if constexpr (M_TILES == 12) {
        if (wave < 4) { t0 = wave * 2; t1 = wave * 2 + 1; }
        else { t0 = 8 + (wave - 4); }
    } else {
        t0 = wave * 2; t1 = wave * 2 + 1;
    }
    if (t0 >= 0) {
        const uint32_t srow = base + static_cast<uint32_t>(t0 * 16 + (lane >> 2));
        if (srow < p.sorted_token_lens) {
            const int32_t tok = p.sorted_token_ids[srow];
            if (tok >= 0 && static_cast<uint32_t>(tok) < p.num_valid_tokens) {
                av0 = a_row_from_slot<FirstStage>(static_cast<uint32_t>(tok), p.top_k, p.top_k_shift) * p.k + k_swiz;
            }
        }
    }
    if (t1 >= 0) {
        const uint32_t srow = base + static_cast<uint32_t>(t1 * 16 + (lane >> 2));
        if (srow < p.sorted_token_lens) {
            const int32_t tok = p.sorted_token_ids[srow];
            if (tok >= 0 && static_cast<uint32_t>(tok) < p.num_valid_tokens) {
                av1 = a_row_from_slot<FirstStage>(static_cast<uint32_t>(tok), p.top_k, p.top_k_shift) * p.k + k_swiz;
            }
        }
    }

    const char* be = reinterpret_cast<const char*>(p.b_ptr) + static_cast<int64_t>(expert) * p.n * p.k / 2;
    const buffer_rsrc_t br = make_buffer_rsrc(be, 0x80000000u);
    const uint32_t n32 = p.n >> 5;
    const uint32_t b_lane = static_cast<uint32_t>(cg * 256 + row * 16);

    vec4_int acc[M_TILES][2];
    dword4_t packed[2];
    union Reg8 { dword2_t d2; vec8_int8 i8; } bd[4];
    union Reg16 { dword4_t d4; vec8_int8 i8[2]; } a[Q_COUNT == 1 ? 4 : 8];

    auto load_a = [&]<int STAGE_BUF>(int stage) {
        const uint32_t off = static_cast<uint32_t>(stage * 64);
        if (t0 >= 0) {
            const uint32_t m0 = static_cast<uint32_t>(STAGE_BUF * STAGE_BYTES + t0 * 1024);
            asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                         :: "v"(av0), "s"(m0), "s"(ar), "s"(off) : "m0", "memory");
        }
        if (t1 >= 0) {
            const uint32_t m0 = static_cast<uint32_t>(STAGE_BUF * STAGE_BYTES + t1 * 1024);
            asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                         :: "v"(av1), "s"(m0), "s"(ar), "s"(off) : "m0", "memory");
        }
        __builtin_hcu_sched_barrier(0);
    };

    auto load_b = [&]<int BUF>(int stage) {
        auto* pr = packed;
        const uint32_t soff = __builtin_hcu_readfirstlane(
            static_cast<uint32_t>((static_cast<uint32_t>(stage) * n32 + static_cast<uint32_t>(bx * 8 + wn)) * 1024u));
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0\n"
                     : "=&v"(pr[BUF]) : "v"(b_lane), "s"(br), "s"(soff) : "memory");
        __builtin_hcu_sched_barrier(0);
    };

    auto read_a_q = [&]<int STAGE_BUF, int Q, int A_OFF>() {
        auto* r = a + A_OFF;
        const uint32_t off = lds_read_base + static_cast<uint32_t>(STAGE_BUF * STAGE_BYTES + Q * 4096);
        asm volatile(
            "ds_read_b128 %0, %4 offset:0\n\t"
            "ds_read_b128 %1, %4 offset:1024\n\t"
            "ds_read_b128 %2, %4 offset:2048\n\t"
            "ds_read_b128 %3, %4 offset:3072\n"
            : "=&v"(r[0].d4), "=&v"(r[1].d4), "=&v"(r[2].d4), "=&v"(r[3].d4)
            : "v"(off) : "memory");
    };

    auto decode = [&]<int BUF>() {
        auto* pr = packed;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            union Pair { uint64_t q; uint32_t d[2]; } src, shift;
            src.d[0] = static_cast<uint32_t>(pr[BUF][nt * 2]);
            src.d[1] = static_cast<uint32_t>(pr[BUF][nt * 2 + 1]);
            asm volatile("v_lshlrev_b64 %0,4,%1\n" : "=v"(shift.q) : "v"(src.q));
            bd[nt * 2].d2     = {static_cast<int32_t>(src.d[0] & 0xf0f0f0f0u), static_cast<int32_t>(shift.d[0] & 0xf0f0f0f0u)};
            bd[nt * 2 + 1].d2 = {static_cast<int32_t>(src.d[1] & 0xf0f0f0f0u), static_cast<int32_t>(shift.d[1] & 0xf0f0f0f0u)};
        }
    };

    auto mma_m4 = [&]<int M_OFF, int A_OFF, bool FIRST>() {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int mi = M_OFF + i;
            const int ai = A_OFF + i;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                if constexpr (FIRST) {
                    vec4_int zero = {};
                    auto* c = acc; auto* ar_r = a; auto* br_r = bd;
                    asm volatile("v_mmac_i32_16x16x32_i8 %0,%1,%2,%3\n"
                                 : "=&v"(c[mi][nt])
                                 : "v"(ar_r[ai].i8[0]), "v"(br_r[nt * 2].i8), "v"(zero));
                } else {
                    acc[mi][nt] = mmac_4interleave_i8(a[ai].i8[0], bd[nt * 2].i8, acc[mi][nt]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int mi = M_OFF + i;
            const int ai = A_OFF + i;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                acc[mi][nt] = mmac_4interleave_i8(a[ai].i8[1], bd[nt * 2 + 1].i8, acc[mi][nt]);
            }
        }
    };

    const int stages = static_cast<int>(p.k >> 6);
    load_a.template operator()<0>(0);
    load_b.template operator()<0>(0);
    asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(packed[0]) :: "memory");
    barrier();

    auto step_body = [&]<int CUR, bool FIRST, bool HAS_NEXT>(int stage) {
        constexpr int NXT = CUR ^ 1;
        read_a_q.template operator()<CUR, 0, 0>();
        if constexpr (Q_COUNT >= 2) {
            read_a_q.template operator()<CUR, 1, 4>();
        }
        auto* pr = packed;
        asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(pr[CUR]) :: "memory");
        __builtin_hcu_sched_barrier(0);
        if constexpr (HAS_NEXT) {
            load_a.template operator()<NXT>(stage + 1);
            load_b.template operator()<NXT>(stage + 1);
        }
        decode.template operator()<CUR>();

        if constexpr (Q_COUNT == 1) {
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
            __builtin_hcu_sched_barrier(0);
            mma_m4.template operator()<0, 0, FIRST>();
        } else if constexpr (Q_COUNT == 2) {
            asm volatile("s_waitcnt lgkmcnt(4)\n" ::: "memory");
            __builtin_hcu_sched_barrier(0);
            mma_m4.template operator()<0, 0, FIRST>();
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
            __builtin_hcu_sched_barrier(0);
            mma_m4.template operator()<4, 4, FIRST>();
        } else if constexpr (Q_COUNT == 3) {
            asm volatile("s_waitcnt lgkmcnt(4)\n" ::: "memory");
            __builtin_hcu_sched_barrier(0);
            mma_m4.template operator()<0, 0, FIRST>();
            read_a_q.template operator()<CUR, 2, 0>();
            asm volatile("s_waitcnt lgkmcnt(4)\n" ::: "memory");
            __builtin_hcu_sched_barrier(0);
            mma_m4.template operator()<4, 4, FIRST>();
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
            __builtin_hcu_sched_barrier(0);
            mma_m4.template operator()<8, 0, FIRST>();
        } else {
            asm volatile("s_waitcnt lgkmcnt(4)\n" ::: "memory");
            __builtin_hcu_sched_barrier(0);
            mma_m4.template operator()<0, 0, FIRST>();
            read_a_q.template operator()<CUR, 2, 0>();
            asm volatile("s_waitcnt lgkmcnt(4)\n" ::: "memory");
            __builtin_hcu_sched_barrier(0);
            mma_m4.template operator()<4, 4, FIRST>();
            read_a_q.template operator()<CUR, 3, 4>();
            asm volatile("s_waitcnt lgkmcnt(4)\n" ::: "memory");
            __builtin_hcu_sched_barrier(0);
            mma_m4.template operator()<8, 0, FIRST>();
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
            __builtin_hcu_sched_barrier(0);
            mma_m4.template operator()<12, 4, FIRST>();
        }

        if constexpr (HAS_NEXT) {
            asm volatile("s_waitcnt vmcnt(1)\n" ::: "memory");
            __builtin_hcu_sched_barrier(0);
            barrier();
        }
    };

    step_body.template operator()<0, true, true>(0);
#pragma unroll 1
    for (int k = 1; k < stages - 1; k += 2) {
        step_body.template operator()<1, false, true>(k);
        step_body.template operator()<0, false, true>(k + 1);
    }
    step_body.template operator()<1, false, false>(stages - 1);

    // Note: scale_b_ptr is already pre-divided by 16 (S/16) per Moe/aiter convention.
    // HIPC W4A8 column layout per 32-col wave tile: r in 0..3 -> col = wave_col + r * 8 + cg * 2 + {0, 1}.
    // Transpose via wave-private 1 KB LDS slice (smem is idle post K-loop) to emit 16B coalesced stores.
    barrier();
    const float* sa = p.scale_a_ptr;
    const float* sb = p.scale_b_ptr + static_cast<int64_t>(expert) * p.n;
    const uint32_t wave_col = static_cast<uint32_t>(bx * 256 + wn * 32);
    float bs[8];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        bs[2 * r]     = sb[wave_col + r * 8u + cg * 2u];
        bs[2 * r + 1] = sb[wave_col + r * 8u + cg * 2u + 1u];
    }

    uint32_t* wave_smem = reinterpret_cast<uint32_t*>(smem) + wn * 256;
    const uint32_t col_base = wave_col + static_cast<uint32_t>(cg * 8);
    const buffer_rsrc_t dr = make_buffer_rsrc(p.d_ptr, 0xffffffffu);
    const uint64_t out_bytes = static_cast<uint64_t>(p.num_valid_tokens) * p.n * 2ull;
    const bool use_buf_store = (out_bytes < 0x80000000ull);

#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        const uint32_t sorted_row = base + static_cast<uint32_t>(mi * 16 + row);
        const int32_t tok_slot = (sorted_row < p.sorted_token_lens) ? p.sorted_token_ids[sorted_row] : -1;
        float as = 0.0f;
        if (tok_slot >= 0 && static_cast<uint32_t>(tok_slot) < p.num_valid_tokens) {
            const uint32_t a_row = a_row_from_slot<FirstStage>(static_cast<uint32_t>(tok_slot), p.top_k, p.top_k_shift);
            as = sa[a_row];
            if constexpr (!FirstStage) {
                as *= p.topk_weights_ptr[tok_slot];
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float v0 = static_cast<float>(acc[mi][0][r]) * as * bs[2 * r];
            float v1 = static_cast<float>(acc[mi][1][r]) * as * bs[2 * r + 1];
            wave_smem[row * 16 + r * 4 + cg] = pack_f32x2<OutT>(v0, v1);
        }
        asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
        const dword4_t out_vec = *reinterpret_cast<const dword4_t*>(wave_smem + row * 16 + cg * 4);
        if (tok_slot >= 0 && static_cast<uint32_t>(tok_slot) < p.num_valid_tokens) {
            if (use_buf_store) {
                const uint32_t boff = static_cast<uint32_t>((static_cast<uint64_t>(tok_slot) * p.n + col_base) * 2ull);
                asm volatile("buffer_store_dwordx4 %0, %1, %2, 0 offen slc\n"
                             :: "v"(out_vec), "v"(boff), "s"(dr) : "memory");
            } else {
                *reinterpret_cast<dword4_t*>(
                    p.d_ptr + static_cast<uint64_t>(tok_slot) * p.n + col_base) = out_vec;
            }
        }
    }
}

// ============================================================================
// Kernel 2: 4P+8C WASP (BM128 x BN512 x BK128, 12 waves = 768 threads, 1 blk/CU)
// ============================================================================
template <bool FirstStage, int M_TILES, typename OutT>
__device__ __forceinline__ void wasp_4p8c_producer(
    const W4A8WaspParams<OutT>& p, int prod_id, int by, int lane) {
    const int stages = static_cast<int>(p.k >> 7);
    const int m0_idx = prod_id * 2;
    const int m1_idx = prod_id * 2 + 1;
    const uint32_t base = static_cast<uint32_t>(by) * 128u;
    const uint32_t k_swiz = static_cast<uint32_t>(((lane & 3) ^ ((lane >> 2) & 3)) << 4);

    uint32_t av0 = 0x80000000u, av1 = 0x80000000u;
    if (m0_idx < M_TILES) {
        const uint32_t srow = base + static_cast<uint32_t>(m0_idx * 16 + (lane >> 2));
        if (srow < p.sorted_token_lens) {
            const int32_t tok0 = p.sorted_token_ids[srow];
            if (tok0 >= 0 && static_cast<uint32_t>(tok0) < p.num_valid_tokens) {
                av0 = a_row_from_slot<FirstStage>(static_cast<uint32_t>(tok0), p.top_k, p.top_k_shift) * p.k + k_swiz;
            }
        }
    }
    if (m1_idx < M_TILES) {
        const uint32_t srow = base + static_cast<uint32_t>(m1_idx * 16 + (lane >> 2));
        if (srow < p.sorted_token_lens) {
            const int32_t tok1 = p.sorted_token_ids[srow];
            if (tok1 >= 0 && static_cast<uint32_t>(tok1) < p.num_valid_tokens) {
                av1 = a_row_from_slot<FirstStage>(static_cast<uint32_t>(tok1), p.top_k, p.top_k_shift) * p.k + k_swiz;
            }
        }
    }

    const buffer_rsrc_t ar = make_buffer_rsrc(p.a_ptr, p.num_a_rows * p.k);

    auto issue_stage = [&](int stage) {
        const uint32_t s_base = static_cast<uint32_t>((stage & 1) * 16384 + m0_idx * 1024);
        const uint32_t off0 = static_cast<uint32_t>(stage * 128);
        const uint32_t off1 = off0 + 64u;
        if (m0_idx < M_TILES) {
            const uint32_t m0_h0 = s_base;
            const uint32_t m0_h1 = s_base + 8192u;
            asm volatile(
                "s_mov_b32 m0, %1\n\t"
                "buffer_load_dwordx4 %0, %3, %4 offen lds\n\t"
                "s_mov_b32 m0, %2\n\t"
                "buffer_load_dwordx4 %0, %3, %5 offen lds\n"
                :: "v"(av0), "s"(m0_h0), "s"(m0_h1), "s"(ar), "s"(off0), "s"(off1)
                : "m0", "memory");
        }
        if (m1_idx < M_TILES) {
            const uint32_t m1_h0 = s_base + 1024u;
            const uint32_t m1_h1 = s_base + 9216u;
            asm volatile(
                "s_mov_b32 m0, %1\n\t"
                "buffer_load_dwordx4 %0, %3, %4 offen lds\n\t"
                "s_mov_b32 m0, %2\n\t"
                "buffer_load_dwordx4 %0, %3, %5 offen lds\n"
                :: "v"(av1), "s"(m1_h0), "s"(m1_h1), "s"(ar), "s"(off0), "s"(off1)
                : "m0", "memory");
        }
        __builtin_hcu_sched_barrier(0);
    };

    issue_stage(0);
    barrier();
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    barrier();

#pragma unroll 1
    for (int s = 1; s < stages; ++s) {
        issue_stage(s);
        barrier();
        asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
        barrier();
    }

    barrier();
    barrier();
}

template <bool FirstStage, int M_TILES, typename OutT>
__device__ __forceinline__ void wasp_4p8c_consumer(
    const W4A8WaspParams<OutT>& p, int consumer_id, int8_t* smem,
    int bx, int by, int expert, int lane) {
    const int row = lane & 15;
    const int cg  = lane >> 4;
    const int wn  = consumer_id;
    const int stages = static_cast<int>(p.k >> 7);
    const uint32_t n32 = p.n >> 5;
    const uint32_t lds_base = static_cast<uint32_t>(reinterpret_cast<size_t>(smem));

    const char* be = reinterpret_cast<const char*>(p.b_ptr) + static_cast<int64_t>(expert) * p.n * p.k / 2;
    const buffer_rsrc_t br = make_buffer_rsrc(be, 0x80000000u);
    const uint32_t b_lane = static_cast<uint32_t>(cg * 256 + row * 16);

    vec4_int acc[M_TILES][4];
    dword4_t packed[2][2];
    union Reg8 { dword2_t d2; vec8_int8 i8; } bd[4];
    union Reg16 { dword4_t d4; vec8_int8 i8[2]; } a[M_TILES];

    auto load_b_half = [&]<int BUF>(int k64) {
        const uint32_t soff = __builtin_hcu_readfirstlane(
            static_cast<uint32_t>((static_cast<uint32_t>(k64) * n32 + static_cast<uint32_t>(bx * 16 + wn * 2)) * 1024u));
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
        asm volatile("s_waitcnt vmcnt(0)\n"
                     : "+v"(r[0]), "+v"(r[1]) :: "memory");
        __builtin_hcu_sched_barrier(0);
    };

    auto read_a = [&]<int BUF, int HALF>() {
        const uint32_t off = lds_base + static_cast<uint32_t>(BUF * 16384 + HALF * 8192 + row * 64 + ((cg ^ (row & 3)) * 16));
        auto* r = a;
#pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            asm volatile("ds_read_b128 %0, %1 offset:%c2\n"
                         : "=&v"(r[mi].d4) : "v"(off), "n"(mi * 1024) : "memory");
        }
    };

    auto decode = [&]<int BUF, int NG>() {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            union Pair { uint64_t q; uint32_t d[2]; } src, shift;
            src.d[0] = static_cast<uint32_t>(packed[BUF][NG][nt * 2]);
            src.d[1] = static_cast<uint32_t>(packed[BUF][NG][nt * 2 + 1]);
            asm volatile("v_lshlrev_b64 %0,4,%1\n" : "=v"(shift.q) : "v"(src.q));
            bd[nt * 2].d2     = {static_cast<int32_t>(src.d[0] & 0xf0f0f0f0u), static_cast<int32_t>(shift.d[0] & 0xf0f0f0f0u)};
            bd[nt * 2 + 1].d2 = {static_cast<int32_t>(src.d[1] & 0xf0f0f0f0u), static_cast<int32_t>(shift.d[1] & 0xf0f0f0f0u)};
        }
    };

    constexpr int HALF_M = (M_TILES + 1) / 2;
    auto mma_group = [&]<int NG, int G, bool FIRST>() {
        constexpr int m_start = G * HALF_M;
        constexpr int m_end = (G == 0) ? HALF_M : M_TILES;
#pragma unroll
        for (int mi = m_start; mi < m_end; ++mi) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                if constexpr (FIRST) {
                    vec4_int zero = {};
                    auto* c = acc; auto* ar_r = a; auto* br_r = bd;
                    asm volatile("v_mmac_i32_16x16x32_i8 %0,%1,%2,%3\n"
                                 : "=&v"(c[mi][NG * 2 + nt])
                                 : "v"(ar_r[mi].i8[0]), "v"(br_r[nt * 2].i8), "v"(zero));
                } else {
                    acc[mi][NG * 2 + nt] = mmac_4interleave_i8(a[mi].i8[0], bd[nt * 2].i8, acc[mi][NG * 2 + nt]);
                }
                acc[mi][NG * 2 + nt] = mmac_4interleave_i8(a[mi].i8[1], bd[nt * 2 + 1].i8, acc[mi][NG * 2 + nt]);
            }
        }
    };

    auto stage_body_C = [&]<int CUR, bool FIRST>(int stage) {
        read_a.template operator()<CUR, 0>();
        wait_b.template operator()<0>();
        decode.template operator()<0, 0>();
        load_b_half.template operator()<1>(stage * 2 + 1);
        asm volatile("s_waitcnt lgkmcnt(%0)\n" :: "n"(M_TILES - HALF_M) : "memory");
        __builtin_hcu_sched_barrier(0);
        mma_group.template operator()<0, 0, FIRST>();
        if constexpr (M_TILES > HALF_M) {
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
            __builtin_hcu_sched_barrier(0);
            mma_group.template operator()<0, 1, FIRST>();
        }
        decode.template operator()<0, 1>();
        mma_group.template operator()<1, 0, FIRST>();
        if constexpr (M_TILES > HALF_M) {
            mma_group.template operator()<1, 1, FIRST>();
        }
        barrier();

        read_a.template operator()<CUR, 1>();
        wait_b.template operator()<1>();
        decode.template operator()<1, 0>();
        if (stage + 1 < stages) {
            load_b_half.template operator()<0>((stage + 1) * 2);
        }
        asm volatile("s_waitcnt lgkmcnt(%0)\n" :: "n"(M_TILES - HALF_M) : "memory");
        __builtin_hcu_sched_barrier(0);
        mma_group.template operator()<0, 0, false>();
        if constexpr (M_TILES > HALF_M) {
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
            __builtin_hcu_sched_barrier(0);
            mma_group.template operator()<0, 1, false>();
        }
        decode.template operator()<1, 1>();
        mma_group.template operator()<1, 0, false>();
        if constexpr (M_TILES > HALF_M) {
            mma_group.template operator()<1, 1, false>();
        }
        barrier();
    };

    auto stage_body_Cp = [&]<int CUR, bool IS_FIRST>(int stage) {
        if constexpr (!IS_FIRST) {
            asm volatile("s_waitcnt lgkmcnt(%0)\n" :: "n"(M_TILES - HALF_M) : "memory");
            __builtin_hcu_sched_barrier(0);
            mma_group.template operator()<0, 0, false>();
            if constexpr (M_TILES > HALF_M) {
                asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                __builtin_hcu_sched_barrier(0);
                mma_group.template operator()<0, 1, false>();
            }
            decode.template operator()<1, 1>();
            mma_group.template operator()<1, 0, false>();
            if constexpr (M_TILES > HALF_M) {
                mma_group.template operator()<1, 1, false>();
            }
        }

        read_a.template operator()<CUR, 0>();
        barrier();

        wait_b.template operator()<0>();
        decode.template operator()<0, 0>();
        load_b_half.template operator()<1>(stage * 2 + 1);
        asm volatile("s_waitcnt lgkmcnt(%0)\n" :: "n"(M_TILES - HALF_M) : "memory");
        __builtin_hcu_sched_barrier(0);
        mma_group.template operator()<0, 0, IS_FIRST>();
        if constexpr (M_TILES > HALF_M) {
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
            __builtin_hcu_sched_barrier(0);
            mma_group.template operator()<0, 1, IS_FIRST>();
        }
        decode.template operator()<0, 1>();
        mma_group.template operator()<1, 0, IS_FIRST>();
        if constexpr (M_TILES > HALF_M) {
            mma_group.template operator()<1, 1, IS_FIRST>();
        }

        read_a.template operator()<CUR, 1>();
        wait_b.template operator()<1>();
        decode.template operator()<1, 0>();
        if (stage + 1 < stages) {
            load_b_half.template operator()<0>((stage + 1) * 2);
        }
        barrier();
    };

    load_b_half.template operator()<0>(0);
    barrier();
    wait_b.template operator()<0>();
    barrier();

    const bool is_Cp = (consumer_id >= 4);
    if (!is_Cp) {
        stage_body_C.template operator()<0, true>(0);
        if (stages > 1) {
            stage_body_C.template operator()<1, false>(1);
        }
#pragma unroll 1
        for (int s = 2; s < stages; s += 2) {
            stage_body_C.template operator()<0, false>(s);
            if (s + 1 < stages) {
                stage_body_C.template operator()<1, false>(s + 1);
            }
        }
    } else {
        stage_body_Cp.template operator()<0, true>(0);
#pragma unroll 1
        for (int s = 1; s < stages - 1; s += 2) {
            stage_body_Cp.template operator()<1, false>(s);
            stage_body_Cp.template operator()<0, false>(s + 1);
        }
        if ((stages & 1) == 0) {
            stage_body_Cp.template operator()<1, false>(stages - 1);
        }
        asm volatile("s_waitcnt lgkmcnt(%0)\n" :: "n"(M_TILES - HALF_M) : "memory");
        __builtin_hcu_sched_barrier(0);
        mma_group.template operator()<0, 0, false>();
        if constexpr (M_TILES > HALF_M) {
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
            __builtin_hcu_sched_barrier(0);
            mma_group.template operator()<0, 1, false>();
        }
        decode.template operator()<1, 1>();
        mma_group.template operator()<1, 0, false>();
        if constexpr (M_TILES > HALF_M) {
            mma_group.template operator()<1, 1, false>();
        }
    }

    // Note: producers have already exited after the final barrier; consumers use wave-private 1 KB LDS slice.
    const float* sa = p.scale_a_ptr;
    const float* sb = p.scale_b_ptr + static_cast<int64_t>(expert) * p.n;
    const uint32_t wave_col = static_cast<uint32_t>(bx * 512 + wn * 64);
    float bs[2][8];
#pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            bs[nh][2 * r]     = sb[wave_col + nh * 32u + r * 8u + cg * 2u];
            bs[nh][2 * r + 1] = sb[wave_col + nh * 32u + r * 8u + cg * 2u + 1u];
        }
    }

    uint32_t* wave_smem = reinterpret_cast<uint32_t*>(smem) + wn * 256;
    const uint32_t base = static_cast<uint32_t>(by) * 128u;
    const uint32_t col_base = wave_col + static_cast<uint32_t>(cg * 8);
    const buffer_rsrc_t dr = make_buffer_rsrc(p.d_ptr, 0xffffffffu);
    const uint64_t out_bytes = static_cast<uint64_t>(p.num_valid_tokens) * p.n * 2ull;
    const bool use_buf_store = (out_bytes < 0x80000000ull);

#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        const uint32_t sorted_row = base + static_cast<uint32_t>(mi * 16 + row);
        const int32_t tok_slot = p.sorted_token_ids[sorted_row];
        float as = 0.0f;
        if (tok_slot >= 0 && static_cast<uint32_t>(tok_slot) < p.num_valid_tokens) {
            const uint32_t a_row = a_row_from_slot<FirstStage>(static_cast<uint32_t>(tok_slot), p.top_k, p.top_k_shift);
            as = sa[a_row];
            if constexpr (!FirstStage) {
                as *= p.topk_weights_ptr[tok_slot];
            }
        }
#pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                float v0 = static_cast<float>(acc[mi][nh * 2][r]) * as * bs[nh][2 * r];
                float v1 = static_cast<float>(acc[mi][nh * 2 + 1][r]) * as * bs[nh][2 * r + 1];
                wave_smem[row * 16 + r * 4 + cg] = pack_f32x2<OutT>(v0, v1);
            }
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
            const dword4_t out_vec = *reinterpret_cast<const dword4_t*>(wave_smem + row * 16 + cg * 4);
            if (tok_slot >= 0 && static_cast<uint32_t>(tok_slot) < p.num_valid_tokens) {
                if (use_buf_store) {
                    const uint32_t boff = static_cast<uint32_t>(
                        (static_cast<uint64_t>(tok_slot) * p.n + col_base + nh * 32u) * 2ull);
                    asm volatile("buffer_store_dwordx4 %0, %1, %2, 0 offen slc\n"
                                 :: "v"(out_vec), "v"(boff), "s"(dr) : "memory");
                } else {
                    *reinterpret_cast<dword4_t*>(
                        p.d_ptr + static_cast<uint64_t>(tok_slot) * p.n + col_base + nh * 32u) = out_vec;
                }
            }
        }
    }
}

template <bool FirstStage, int M_TILES, typename OutT>
__device__ __forceinline__ void wasp_4p8c_dispatch(
    const W4A8WaspParams<OutT>& p, int wave, int lane, int8_t* smem, int bx, int by, int expert) {
    if (wave < 4) {
        wasp_4p8c_producer<FirstStage, M_TILES, OutT>(p, wave, by, lane);
    } else {
        wasp_4p8c_consumer<FirstStage, M_TILES, OutT>(p, wave - 4, smem, bx, by, expert, lane);
    }
}

template <bool FirstStage, typename OutT>
__global__ __launch_bounds__(768, 1)
void w4a8_4p8c_bn512_moe_kernel(W4A8WaspParams<OutT> p) {
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const uint32_t base = static_cast<uint32_t>(by) * 128u;
    const uint32_t total_padded = static_cast<uint32_t>(__builtin_hcu_readfirstlane(p.num_tokens_post_pad[0]));
    if (base >= total_padded) return;

    const int expert = __builtin_hcu_readfirstlane(p.expert_ids[by]);
    if (expert < 0) {
        zero_remote_expert_tile<OutT, 128, 512, 768>(p, bx, by);
        return;
    }

    const int wave = __builtin_hcu_readfirstlane(threadIdx.x >> 6);
    const int lane = threadIdx.x & 63;
    if (wave < 4) {
        asm volatile("s_setprio 0\n" ::: "memory");
    } else if (wave < 8) {
        asm volatile("s_setprio 1\n" ::: "memory");
    } else {
        asm volatile("s_setprio 2\n" ::: "memory");
    }

    extern __shared__ int8_t smem[];
    auto has_row = [&](uint32_t off) -> bool {
        const uint32_t idx = base + off;
        if (idx >= p.sorted_token_lens) return false;
        const int32_t tok = __builtin_hcu_readfirstlane(p.sorted_token_ids[idx]);
        return tok >= 0 && static_cast<uint32_t>(tok) < p.num_valid_tokens;
    };

    if (has_row(64u)) {
        if (has_row(96u)) {
            if (has_row(112u)) wasp_4p8c_dispatch<FirstStage, 8, OutT>(p, wave, lane, smem, bx, by, expert);
            else               wasp_4p8c_dispatch<FirstStage, 7, OutT>(p, wave, lane, smem, bx, by, expert);
        } else {
            if (has_row(80u))  wasp_4p8c_dispatch<FirstStage, 6, OutT>(p, wave, lane, smem, bx, by, expert);
            else               wasp_4p8c_dispatch<FirstStage, 5, OutT>(p, wave, lane, smem, bx, by, expert);
        }
    } else {
        if (has_row(32u)) {
            if (has_row(48u))  wasp_4p8c_dispatch<FirstStage, 4, OutT>(p, wave, lane, smem, bx, by, expert);
            else               wasp_4p8c_dispatch<FirstStage, 3, OutT>(p, wave, lane, smem, bx, by, expert);
        } else {
            if (has_row(16u))  wasp_4p8c_dispatch<FirstStage, 2, OutT>(p, wave, lane, smem, bx, by, expert);
            else               wasp_4p8c_dispatch<FirstStage, 1, OutT>(p, wave, lane, smem, bx, by, expert);
        }
    }
}

// ============================================================================
// Kernel 3: BK128 Rolling (BM128 x BN512 x BK128, 8w x 2 blocks/CU)
// ============================================================================
template <bool FirstStage, int M_TILES, typename OutT>
__device__ __forceinline__ void compute_tile_bk128(
    const W4A8WaspParams<OutT>& p, int bx, int by, int expert) {
    const int tid = threadIdx.x;
    const int wave = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int wn = wave;
    const uint32_t base = __builtin_hcu_readfirstlane(static_cast<uint32_t>(by) * 128u);

    extern __shared__ int8_t smem[];
    const uint32_t lds_base = static_cast<uint32_t>(reinterpret_cast<size_t>(smem));
    const uint32_t read_a_base = lds_base + static_cast<uint32_t>((lane & 15) * 64 + (((lane >> 4) ^ (lane & 3)) * 16));

    const buffer_rsrc_t ar = make_buffer_rsrc(p.a_ptr, p.num_a_rows * p.k);
    uint32_t av = 0x80000000u;
    if (wave < M_TILES) {
        const uint32_t sorted_row = base + static_cast<uint32_t>(wave * 16 + (lane >> 2));
        const int32_t tok_slot = p.sorted_token_ids[sorted_row];
        if (static_cast<uint32_t>(tok_slot) < p.num_valid_tokens) {
            const uint32_t a_row = a_row_from_slot<FirstStage>(
                static_cast<uint32_t>(tok_slot), p.top_k, p.top_k_shift);
            av = a_row * p.k + static_cast<uint32_t>(((tid & 3) ^ ((tid >> 2) & 3)) << 4);
        }
    }

    const char* be = reinterpret_cast<const char*>(p.b_ptr) + static_cast<int64_t>(expert) * p.n * p.k / 2;
    const buffer_rsrc_t br = make_buffer_rsrc(be, 0x80000000u);
    const uint32_t n32 = p.n >> 5;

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
                : "m0", "memory");
        }
        __builtin_hcu_sched_barrier(0);
    };

    const uint32_t b_lane = static_cast<uint32_t>((lane >> 4) * 256 + (lane & 15) * 16);
    auto load_b_half = [&]<int BUF>(int k64) {
        const uint32_t soff = __builtin_hcu_readfirstlane(
            static_cast<uint32_t>((static_cast<uint32_t>(k64) * n32 + static_cast<uint32_t>(bx * 16 + wn * 2)) * 1024u));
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
        asm volatile("s_waitcnt vmcnt(0)\n"
                     : "+v"(r[0]), "+v"(r[1]) :: "memory");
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
        if constexpr (M_TILES > HALF_M) {
            mma_nt.template operator()<0, 1, 1, FIRST>();
        }
        decode_nt.template operator()<0, 1, 0>();
        mma_nt.template operator()<1, 0, 0, FIRST>();
        if constexpr (M_TILES > HALF_M) {
            mma_nt.template operator()<1, 0, 1, FIRST>();
        }
        decode_nt.template operator()<0, 1, 1>();
        mma_nt.template operator()<1, 1, 0, FIRST>();
        if constexpr (M_TILES > HALF_M) {
            mma_nt.template operator()<1, 1, 1, FIRST>();
        }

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
        if constexpr (M_TILES > HALF_M) {
            mma_nt.template operator()<0, 1, 1, false>();
        }
        decode_nt.template operator()<1, 1, 0>();
        mma_nt.template operator()<1, 0, 0, false>();
        if constexpr (M_TILES > HALF_M) {
            mma_nt.template operator()<1, 0, 1, false>();
        }
        decode_nt.template operator()<1, 1, 1>();
        mma_nt.template operator()<1, 1, 0, false>();
        if constexpr (M_TILES > HALF_M) {
            mma_nt.template operator()<1, 1, 1, false>();
        }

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
    const int ep_lane = threadIdx.x & 63;
    const int row = ep_lane & 15;
    const int cg = ep_lane >> 4;
    const float* sa = p.scale_a_ptr;
    const float* sb = p.scale_b_ptr + static_cast<int64_t>(expert) * p.n;
    const uint32_t wave_col = __builtin_hcu_readfirstlane(static_cast<uint32_t>(bx * 512 + wn * 64));
    const uint32_t col_base = wave_col + static_cast<uint32_t>(cg * 8);
    const buffer_rsrc_t dr = make_buffer_rsrc(p.d_ptr, 0xffffffffu);
    const bool use_buf_store = __builtin_hcu_readfirstlane(
        static_cast<uint64_t>(p.num_valid_tokens) * p.n * 2ull < 0x80000000ull ? 1 : 0) != 0;
    const uint32_t lds_ep_base = static_cast<uint32_t>(reinterpret_cast<size_t>(smem))
                                 + __builtin_hcu_readfirstlane(static_cast<uint32_t>(wn * 1024));
    const uint32_t lds_ep_wr = lds_ep_base + static_cast<uint32_t>((row * 16 + cg) * 4);
    const uint32_t lds_ep_rd = lds_ep_base + static_cast<uint32_t>((row * 16 + cg * 4) * 4);

#pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
        float bs[8];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            bs[2 * r]     = sb[wave_col + nh * 32u + r * 8u + cg * 2u];
            bs[2 * r + 1] = sb[wave_col + nh * 32u + r * 8u + cg * 2u + 1u];
        }
#pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            const int32_t tok_slot = p.sorted_token_ids[base + static_cast<uint32_t>(mi * 16 + row)];
            const bool valid = static_cast<uint32_t>(tok_slot) < p.num_valid_tokens;
            float as = 0.0f;
            if (valid) {
                const uint32_t a_row = a_row_from_slot<FirstStage>(
                    static_cast<uint32_t>(tok_slot), p.top_k, p.top_k_shift);
                as = sa[a_row];
                if constexpr (!FirstStage) {
                    as *= p.topk_weights_ptr[tok_slot];
                }
            }
            uint32_t p0 = pack_f32x2<OutT>(
                static_cast<float>(acc[mi][nh * 2][0]) * as * bs[0],
                static_cast<float>(acc[mi][nh * 2 + 1][0]) * as * bs[1]);
            uint32_t p1 = pack_f32x2<OutT>(
                static_cast<float>(acc[mi][nh * 2][1]) * as * bs[2],
                static_cast<float>(acc[mi][nh * 2 + 1][1]) * as * bs[3]);
            uint32_t p2 = pack_f32x2<OutT>(
                static_cast<float>(acc[mi][nh * 2][2]) * as * bs[4],
                static_cast<float>(acc[mi][nh * 2 + 1][2]) * as * bs[5]);
            uint32_t p3 = pack_f32x2<OutT>(
                static_cast<float>(acc[mi][nh * 2][3]) * as * bs[6],
                static_cast<float>(acc[mi][nh * 2 + 1][3]) * as * bs[7]);
            asm volatile(
                "ds_write_b32 %4, %0 offset:0\n\t"
                "ds_write_b32 %4, %1 offset:16\n\t"
                "ds_write_b32 %4, %2 offset:32\n\t"
                "ds_write_b32 %4, %3 offset:48\n\t"
                "s_waitcnt lgkmcnt(0)\n"
                :: "v"(p0), "v"(p1), "v"(p2), "v"(p3), "v"(lds_ep_wr) : "memory");
            dword4_t out_vec;
            asm volatile(
                "ds_read_b128 %0, %1 offset:0\n\t"
                "s_waitcnt lgkmcnt(0)\n"
                : "=&v"(out_vec) : "v"(lds_ep_rd) : "memory");
            if (valid) {
                if (use_buf_store) {
                    const uint32_t boff = static_cast<uint32_t>(
                        (static_cast<uint64_t>(tok_slot) * p.n + col_base + nh * 32u) * 2ull);
                    asm volatile("buffer_store_dwordx4 %0, %1, %2, 0 offen slc\n"
                                 :: "v"(out_vec), "v"(boff), "s"(dr) : "memory");
                } else {
                    *reinterpret_cast<dword4_t*>(
                        p.d_ptr + static_cast<uint64_t>(tok_slot) * p.n + col_base + nh * 32u) = out_vec;
                }
            }
        }
    }
}

template <bool FirstStage, int AlignBM, typename OutT>
__global__ __launch_bounds__(512, 2) __attribute__((amdgpu_waves_per_eu(4, 4)))
void w4a8_bk128_bn512_moe_kernel(W4A8WaspParams<OutT> p) {
    static_assert(AlignBM == 128 || AlignBM == 256);
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const uint32_t base = static_cast<uint32_t>(by) * 128u;
    const uint32_t total_padded = static_cast<uint32_t>(__builtin_hcu_readfirstlane(p.num_tokens_post_pad[0]));
    if (base >= total_padded) return;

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
// Kernel 4: BM256 x BN512 x BK128 (16 waves, 1 block/CU, 64KB LDS, 0 spill)
//   - B_SLC=false (profile 401): standard L2 B-caching (best when >1 blk/expert, e.g. 8K-16K)
//   - B_SLC=true  (profile 402): streaming L2 bypass for B to keep A hot in L2 (best at 1K-6K)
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
            if constexpr (HAS_NEXT) {
                load_a.template operator()<NXT>(stage + 1);
            }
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
            if constexpr (HAS_NEXT) {
                load_b_half.template operator()<0>((stage + 1) * 2);
            }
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

            if constexpr (HAS_NEXT) {
                barrier();
            }
        };

        step.template operator()<0, true, true>(0);
#pragma unroll 1
        for (int k = 1; k < stages - 1; k += 2) {
            step.template operator()<1, false, true>(k);
            step.template operator()<0, false, true>(k + 1);
        }
        step.template operator()<1, false, false>(stages - 1);

        barrier();
        const uint32_t row = (b_lane >> 4) & 15u;
        const uint32_t cg = b_lane >> 8;
        const float* sa = p.scale_a_ptr;
        const float* sb = p.scale_b_ptr + static_cast<int64_t>(expert) * p.n;
        const uint32_t wave_col = __builtin_hcu_readfirstlane(static_cast<uint32_t>(bx * 512 + wn * 64));
        const uint32_t col_base = wave_col + cg * 8u;
        const buffer_rsrc_t dr = make_buffer_rsrc(p.d_ptr, 0xffffffffu);
        const uint32_t lds_ep_base = static_cast<uint32_t>(reinterpret_cast<size_t>(smem))
                                     + __builtin_hcu_readfirstlane(static_cast<uint32_t>(wave * 1024));
        const uint32_t lds_ep_wr = lds_ep_base + (row * 16u + cg) * 4u;
        const uint32_t lds_ep_rd = lds_ep_base + (row * 16u + cg * 4u) * 4u;
        const uint32_t m_base = base + __builtin_hcu_readfirstlane(static_cast<uint32_t>(wm * 128));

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
                uint32_t p0 = pack_f32x2<OutT>(float(acc[mi][nh*2][0])*as*bs[0], float(acc[mi][nh*2+1][0])*as*bs[1]);
                uint32_t p1 = pack_f32x2<OutT>(float(acc[mi][nh*2][1])*as*bs[2], float(acc[mi][nh*2+1][1])*as*bs[3]);
                uint32_t p2 = pack_f32x2<OutT>(float(acc[mi][nh*2][2])*as*bs[4], float(acc[mi][nh*2+1][2])*as*bs[5]);
                uint32_t p3 = pack_f32x2<OutT>(float(acc[mi][nh*2][3])*as*bs[6], float(acc[mi][nh*2+1][3])*as*bs[7]);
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
                    const uint32_t boff = static_cast<uint32_t>(
                        (static_cast<uint64_t>(tok) * p.n + col_base + nh * 32u) * 2ull);
                    asm volatile("buffer_store_dwordx4 %0, %1, %2, 0 offen slc\n"
                                 :: "v"(out_vec), "v"(boff), "s"(dr) : "memory");
                }
            }
        }
    };

    if (wm == 0) {
        run_wave.template operator()<W0_TILES>();
    } else {
        if constexpr (W1_TILES > 0) {
            run_wave.template operator()<W1_TILES>();
        }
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

template <typename OutT>
inline W4A8WaspParams<OutT> build_w4a8_wasp_params(const GemmParams_w4a8<char, OutT>& p) {
    int32_t top_k_shift = -1;
    if (p.top_k > 0 && (p.top_k & (p.top_k - 1u)) == 0u) {
        top_k_shift = 0;
        uint32_t v = p.top_k;
        while (v > 1u) { v >>= 1u; ++top_k_shift; }
    }
    W4A8WaspParams<OutT> out{};
    out.a_ptr = reinterpret_cast<const int8_t*>(p.ptr_A);
    out.b_ptr = reinterpret_cast<const int8_t*>(p.ptr_B0);
    out.d_ptr = p.ptr_C;
    out.scale_a_ptr = p.ptr_A_scale;
    out.scale_b_ptr = p.ptr_B_scale;
    out.topk_weights_ptr = p.topk_weights;
    out.sorted_token_ids = p.sorted_token_ids;
    out.expert_ids = p.expert_ids;
    out.num_tokens_post_pad = p.num_tokens_post_pad_ptr;
    out.num_a_rows = p.size_m;
    out.num_valid_tokens = p.size_m * p.top_k;
    out.sorted_token_lens = p.sorted_token_lens;
    out.n = p.size_n;
    out.k = p.size_k;
    out.top_k = p.top_k;
    out.top_k_shift = top_k_shift;
    return out;
}

} // namespace moe_c_w4a8_wasp

template <bool FirstStage, int BlockM, typename OutT>
void launch_moe_w4a8_m3_bf(const GemmParams_w4a8<char, OutT>& p) {
    static_assert(BlockM == 64 || BlockM == 128 || BlockM == 192 || BlockM == 256);
    TORCH_CHECK(p.size_n % 256 == 0, "W4A8 M3-BF requires size_n % 256 == 0, got ", p.size_n);
    TORCH_CHECK(p.size_k >= 128 && p.size_k % 128 == 0, "W4A8 M3-BF requires size_k >= 128 and % 128 == 0, got ", p.size_k);
    TORCH_CHECK(FirstStage || p.topk_weights, "W4A8 M3-BF GEMM2 requires topk_weights");
    TORCH_CHECK(static_cast<uint64_t>(p.size_m) * p.size_k < 0x80000000ull,
                "W4A8 M3-BF input exceeds 2 GiB buffer addressing range");
    TORCH_CHECK(static_cast<uint64_t>(p.size_n) * p.size_k / 2 < 0x80000000ull,
                "W4A8 M3-BF expert weights exceed 2 GiB buffer addressing range");
    if (p.size_m == 0 || p.sorted_token_lens == 0) return;

    auto params = moe_c_w4a8_wasp::build_w4a8_wasp_params<OutT>(p);
    const dim3 grid(p.size_n / 256, (p.sorted_token_lens + BlockM - 1) / BlockM, 1);
    const dim3 block(512, 1, 1);
    constexpr size_t kSmemBytes = static_cast<size_t>(2 * BlockM * 64);
    hipLaunchKernelGGL(
        (moe_c_w4a8_wasp::w4a8_m3_bf_kernel<FirstStage, BlockM / 16, OutT>),
        grid, block, kSmemBytes, at::cuda::getCurrentHIPStream(), params);
}

template <bool FirstStage, int BlockM, typename OutT>
void launch_moe_w4a8_wasp_4p8c_bn512(const GemmParams_w4a8<char, OutT>& p) {
    static_assert(BlockM == 128);
    TORCH_CHECK(p.size_n % 512 == 0, "W4A8 4P+8C WASP requires size_n % 512 == 0, got ", p.size_n);
    TORCH_CHECK(p.size_k >= 128 && p.size_k % 128 == 0, "W4A8 4P+8C WASP requires size_k >= 128 and % 128 == 0, got ", p.size_k);
    TORCH_CHECK(FirstStage || p.topk_weights, "W4A8 4P+8C WASP GEMM2 requires topk_weights");
    TORCH_CHECK(static_cast<uint64_t>(p.size_m) * p.size_k < 0x80000000ull,
                "W4A8 4P+8C WASP input exceeds 2 GiB buffer addressing range");
    TORCH_CHECK(static_cast<uint64_t>(p.size_n) * p.size_k / 2 < 0x80000000ull,
                "W4A8 4P+8C WASP expert weights exceed 2 GiB buffer addressing range");
    if (p.size_m == 0 || p.sorted_token_lens == 0) return;

    auto params = moe_c_w4a8_wasp::build_w4a8_wasp_params<OutT>(p);
    const dim3 grid(p.size_n / 512, (p.sorted_token_lens + 127) / 128, 1);
    const dim3 block(768, 1, 1);
    constexpr size_t kSmemBytes = 2u * 128u * 128u;
    hipLaunchKernelGGL(
        (moe_c_w4a8_wasp::w4a8_4p8c_bn512_moe_kernel<FirstStage, OutT>),
        grid, block, kSmemBytes, at::cuda::getCurrentHIPStream(), params);
}

template <bool FirstStage, int BlockM, typename OutT>
void launch_moe_w4a8_bk128_bn512(const GemmParams_w4a8<char, OutT>& p) {
    static_assert(BlockM == 128 || BlockM == 256);
    TORCH_CHECK(p.size_n % 512 == 0, "W4A8 BK128 requires size_n % 512 == 0, got ", p.size_n);
    TORCH_CHECK(p.size_k >= 128 && p.size_k % 128 == 0, "W4A8 BK128 requires size_k >= 128 and % 128 == 0, got ", p.size_k);
    TORCH_CHECK(FirstStage || p.topk_weights, "W4A8 BK128 GEMM2 requires topk_weights");
    TORCH_CHECK(static_cast<uint64_t>(p.size_m) * p.size_k < 0x80000000ull,
                "W4A8 BK128 input exceeds 2 GiB buffer addressing range");
    TORCH_CHECK(static_cast<uint64_t>(p.size_n) * p.size_k / 2 < 0x80000000ull,
                "W4A8 BK128 expert weights exceed 2 GiB buffer addressing range");
    if (p.size_m == 0 || p.sorted_token_lens == 0) return;

    auto params = moe_c_w4a8_wasp::build_w4a8_wasp_params<OutT>(p);
    const dim3 grid(p.size_n / 512, (p.sorted_token_lens + 127) / 128, 1);
    const dim3 block(512, 1, 1);
    constexpr size_t kSmemBytes = 2u * 128u * 128u;
    hipLaunchKernelGGL(
        (moe_c_w4a8_wasp::w4a8_bk128_bn512_moe_kernel<FirstStage, BlockM, OutT>),
        grid, block, kSmemBytes, at::cuda::getCurrentHIPStream(), params);
}

template <bool FirstStage, bool B_SLC, typename OutT>
void launch_moe_w4a8_bm256_bn512(const GemmParams_w4a8<char, OutT>& p) {
    TORCH_CHECK(p.size_n % 512 == 0, "W4A8 BM256xBN512 requires size_n % 512 == 0, got ", p.size_n);
    TORCH_CHECK(p.size_k >= 256 && p.size_k % 256 == 0, "W4A8 BM256xBN512 requires size_k >= 256 and % 256 == 0, got ", p.size_k);
    TORCH_CHECK(FirstStage || p.topk_weights, "W4A8 BM256xBN512 GEMM2 requires topk_weights");
    TORCH_CHECK(static_cast<uint64_t>(p.size_m) * p.size_k < 0x80000000ull,
                "W4A8 BM256xBN512 input exceeds 2 GiB buffer addressing range");
    TORCH_CHECK(static_cast<uint64_t>(p.size_n) * p.size_k / 2 < 0x80000000ull,
                "W4A8 BM256xBN512 expert weights exceed 2 GiB buffer addressing range");
    if (p.size_m == 0 || p.sorted_token_lens == 0) return;

    auto params = moe_c_w4a8_wasp::build_w4a8_wasp_params<OutT>(p);
    const dim3 grid(p.size_n / 512, (p.sorted_token_lens + 255) / 256, 1);
    const dim3 block(1024, 1, 1);
    constexpr size_t kSmemBytes = 2u * 256u * 128u;
    hipLaunchKernelGGL(
        (moe_c_w4a8_wasp::w4a8_bm256_bn512_moe_kernel<FirstStage, B_SLC, OutT>),
        grid, block, kSmemBytes, at::cuda::getCurrentHIPStream(), params);
}
