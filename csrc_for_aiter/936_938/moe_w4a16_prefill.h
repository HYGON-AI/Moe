// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
//
// General W4A16 MoE Prefill GEMM (StreamHalfK, BM in {64, 128}, BN = 256, 8 waves/block).
// Supports arbitrary K (positive multiple of 256), N (positive multiple of 256),
// GS in {32, 128}, BF16/FP16, and Up / UpSilu / DownWeighted epilogues.
#pragma once

#include "moe_w4a16_common.h"

namespace w4a16_prefill
{

using namespace w4a16_common;

constexpr int kBN = 256;
constexpr int kNN = 2;
constexpr int kWarps = kBN / (16 * kNN); // 8 warps = 512 threads, 2 blocks/CU = 16 waves/CU

template <typename T, int GS, W4A16Epilogue Epilogue, int BM>
__global__ void __launch_bounds__(kWarps * 64)
    __attribute__((amdgpu_waves_per_eu(4, 8))) moe_w4a16_prefill_kernel(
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
    int top_k)
{
    constexpr int WARPS = kWarps;
    constexpr int NN = kNN;
    constexpr int AH = 2; // A staged in two 64-K half-steps per 128-K step (half LDS -> 2 blocks/CU)
    constexpr bool MUL_TOPK = Epilogue == W4A16Epilogue::DownWeighted;
    constexpr bool SILU = Epilogue == W4A16Epilogue::UpSilu;
    constexpr int NT = WARPS * 64;
    constexpr int NM = BM / 16;
    constexpr int ROW_CHUNKS = BK * (int)sizeof(T) / 16; // 16
    constexpr int CHUNKS = ROW_CHUNKS / AH;              // 8
    constexpr int STAGE_CHUNKS = BM * CHUNKS;
    constexpr int A_LOADS = (STAGE_CHUNKS + NT - 1) / NT;
    static_assert(BM == 64 || BM == 128, "StreamHalfK supports BM = 64 or 128");
    static_assert(ROW_CHUNKS == 16 && NT == 512, "tile shape");

    const int m_block = blockIdx.y;
    const int num_valid = size_m * top_k;
    if (m_block * BM >= num_tokens_post_pad[0] || sorted_token_ids[m_block * BM] >= num_valid)
        return;

    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int warp = __builtin_hcu_readfirstlane(tid >> 6);
    const int lrow = lane & 15;
    const int lk = lane >> 4;
    const int expert = expert_ids[m_block];
    const int m_base = m_block * BM;
    const int steps = size_k / BK;

    extern __shared__ i32x4 lds_a[];

    // ---- A gather -------------------------------------------------------------------------------
    const __amdgpu_buffer_rsrc_t rsrc_a = make_rsrc(input);
    int a_off[A_LOADS];
    int a_lds[A_LOADS];
#pragma unroll
    for (int i = 0; i < A_LOADS; i++)
    {
        const int slot = min(i * NT + tid, STAGE_CHUNKS - 1);
        const int row = slot / CHUNKS;
        const int chunk = slot % CHUNKS;
        const int gchunk = 4 * (chunk >> 1) + (chunk & 1);
        const int tok = sorted_token_ids[min(m_base + row, sorted_token_lens - 1)];
        const int src = tok < num_valid ? tok / top_k : 0;
        a_off[i] = src * size_k * (int)sizeof(T) + gchunk * 16;
        a_lds[i] = ((row / 16) * CHUNKS + chunk) * 16 + ((row & 15) ^ (chunk & 7));
    }

    // ---- B / scale setup: N-tile-major pre-shuffled [E, N/16, K/128, 4(lk), 16(lrow), 4(u)] ----
    const int groups = size_k / GS;
    const int lgrp = scale_lane_group<GS>(lk);
    const __amdgpu_buffer_rsrc_t rsrc_b = make_rsrc(qweight + (size_t)expert * size_n * (size_k / 8));
    const __amdgpu_buffer_rsrc_t rsrc_s = make_rsrc(weight_scale + (size_t)expert * size_n * groups);
    const int n_tile_stride = steps * 1024;
    constexpr int NH = SILU ? NN / 2 : NN;
    const int up_rows = SILU ? size_n / 2 : 0;
    const int n_warp = blockIdx.x * (kBN / (NN / NH)) + warp * 16 * NH;

    auto wcol = [&](int t, int j) {
        return n_warp + 16 * (t % NH) + j + (t >= NH ? up_rows : 0);
    };
    auto s_offset = [&](int t, int step) {
        return (wcol(t, lrow) * groups + lgrp * steps + step) * (int)sizeof(T);
    };

    auto load_a = [&](i32x4 (&regs)[A_LOADS], int q) {
        const int off = (q >> 1) * BK * (int)sizeof(T) + (q & 1) * 32;
#pragma unroll
        for (int i = 0; i < A_LOADS; i++)
            if (A_LOADS * NT == STAGE_CHUNKS || i * NT + tid < STAGE_CHUNKS)
                regs[i] = __builtin_hcu_raw_buffer_load_b128(rsrc_a, a_off[i] + off, 0, 0);
    };
    auto store_a = [&](const i32x4 (&regs)[A_LOADS], int stage) {
#pragma unroll
        for (int i = 0; i < A_LOADS; i++)
        {
            if (A_LOADS * NT == STAGE_CHUNKS || i * NT + tid < STAGE_CHUNKS)
            {
                i32x4 v = regs[i];
                if constexpr (!std::is_same_v<T, __hip_bfloat16>)
                    v = permute_a_pairs(v);
                lds_a[stage * STAGE_CHUNKS + a_lds[i]] = v;
            }
        }
    };
    auto load_b = [&](i32x4 (&regs)[NN], int step) {
#pragma unroll
        for (int t = 0; t < NN; t++)
        {
            const int n_tile = (n_warp + 16 * (t % NH) + (t >= NH ? up_rows : 0)) >> 4;
            regs[t] = __builtin_hcu_raw_buffer_load_b128(
                rsrc_b, lane * 16, __builtin_hcu_readfirstlane(n_tile * n_tile_stride + step * 1024), 0);
        }
    };
    auto load_s = [&](auto sc_tag, u32x2 (&regs)[NN], int step) {
        constexpr int SC = decltype(sc_tag)::value;
#pragma unroll
        for (int t = 0; t < NN; t++)
        {
            if constexpr (SC == 4)
                regs[t] = __builtin_bit_cast(u32x2, __builtin_hcu_raw_buffer_load_b64(rsrc_s, s_offset(t, step), 0, 0));
            else
                regs[t][0] = (uint32_t)__builtin_hcu_raw_buffer_load_b32(rsrc_s, s_offset(t, step), 0, 0);
        }
    };

    f32x4 acc[NM][NN];
#pragma unroll
    for (int mt = 0; mt < NM; mt++)
#pragma unroll
        for (int t = 0; t < NN; t++)
            acc[mt][t] = f32x4{0.f, 0.f, 0.f, 0.f};

    auto compute = [&](int stage, const i32x4 (&breg)[NN], const u32x2 (&sreg)[NN], int k, int h) {
        DeqScale ds[NN];
#pragma unroll
        for (int t = 0; t < NN; t++)
            ds[t] = make_scale<T>((sreg[t][k >> 1] >> ((k & 1) * 16)) & 0xffffu);
        const i32x4 *a_stage = lds_a + stage * STAGE_CHUNKS;
        auto load_frag = [&](i32x4 (&a)[NM], int u) {
            const int c = 2 * lk + (u & 1);
#pragma unroll
            for (int mt = 0; mt < NM; mt++)
                a[mt] = a_stage[(mt * CHUNKS + c) * 16 + (lrow ^ (c & 7))];
        };
        i32x4 a_cur[NM];
        load_frag(a_cur, 2 * h);
#pragma unroll
        for (int uu = 0; uu < 2; uu++)
        {
            const int u = uu + 2 * h;
#pragma unroll
            for (int t = 0; t < NN; t++)
            {
                const i32x4 b = dequant8<T>((uint32_t)breg[t][u], ds[t]);
                const i32x2 b0 = {b[0], b[1]}, b1 = {b[2], b[3]};
#pragma unroll
                for (int mt = 0; mt < NM; mt++)
                {
                    const i32x2 a0 = {a_cur[mt][0], a_cur[mt][1]}, a1 = {a_cur[mt][2], a_cur[mt][3]};
                    acc[mt][t] = mmac<T>(a0, b0, acc[mt][t]);
                    acc[mt][t] = mmac<T>(a1, b1, acc[mt][t]);
                }
            }
            if (uu == 0)
                load_frag(a_cur, u + 1);
        }
    };

    int row_tok[NM];
    float row_w[MUL_TOPK ? NM : 1];
#pragma unroll
    for (int mt = 0; mt < NM; mt++)
        row_tok[mt] = sorted_token_ids[min(m_base + mt * 16 + lrow, sorted_token_lens - 1)];
    if constexpr (MUL_TOPK)
    {
#pragma unroll
        for (int mt = 0; mt < NM; mt++)
            row_w[mt] = row_tok[mt] < num_valid ? topk_weights[row_tok[mt]] : 1.f;
    }

    i32x4 areg[A_LOADS];
    i32x4 b0[NN], b1[NN];
    u32x2 sc[NN], sc_next[NN];

    auto pipeline = [&](auto sc_tag) {
        constexpr int SC = decltype(sc_tag)::value;
        const int halves = steps * AH;
        load_a(areg, 0);
        load_b(b0, 0);
        load_s(sc_tag, sc, 0);
        load_b(b1, 1);
        store_a(areg, 0);
        load_a(areg, 1);
        lds_barrier();
        for (int s = 0; s < steps; s += SC)
        {
            load_s(sc_tag, sc_next, min(s + SC, steps - SC));
#pragma unroll
            for (int k = 0; k < SC; k++)
            {
                const int st = s + k;
                i32x4 (&bc)[NN] = (k & 1) ? b1 : b0;
                compute(0, bc, sc, k, 0);
                store_a(areg, 1);
                load_a(areg, min(2 * st + 2, halves - 1));
                lds_barrier();
                compute(1, bc, sc, k, 1);
                store_a(areg, 0);
                load_a(areg, min(2 * st + 3, halves - 1));
                load_b(bc, min(st + 2, steps - 1));
                lds_barrier();
            }
#pragma unroll
            for (int t = 0; t < NN; t++)
                sc[t] = sc_next[t];
        }
    };

    if (steps % 4 == 0)
        pipeline(std::integral_constant<int, 4>{});
    else
        pipeline(std::integral_constant<int, 2>{});

    // ---- Epilogue: 4x4 butterfly transpose packs 4 contiguous columns 4*lk+[0..3] per 16-col tile
#pragma unroll
    for (int mt = 0; mt < NM; mt++)
    {
        const int tok = row_tok[mt];
        if constexpr (SILU)
        {
            uint32_t packed[2 * NH];
#pragma unroll
            for (int t = 0; t < NH; t++)
            {
                const f32x4 g = acc[mt][t], u = acc[mt][t + NH];
                const f32x2 lo = silu_mul2<T>(f32x2{g[0], g[1]}, f32x2{u[0], u[1]});
                const f32x2 hi = silu_mul2<T>(f32x2{g[2], g[3]}, f32x2{u[2], u[3]});
                const f32x4 tr = transpose_4x4_f32(f32x4{lo[0], lo[1], hi[0], hi[1]}, lrow, lk);
                packed[2 * t] = pack2<T>(tr[0], tr[1]);
                packed[2 * t + 1] = pack2<T>(tr[2], tr[3]);
            }
            if (tok < num_valid)
            {
#pragma unroll
                for (int t = 0; t < NH; t++)
                {
                    T *dst = output + (size_t)tok * (size_n / 2) + n_warp + 16 * t + 4 * lk;
                    __builtin_nontemporal_store(
                        i32x2{(int)packed[2 * t], (int)packed[2 * t + 1]}, reinterpret_cast<i32x2 *>(dst));
                }
            }
        }
        else
        {
            float w = 1.f;
            if constexpr (MUL_TOPK)
                w = row_w[mt];
            const f32x2 w2 = {w, w};
            uint32_t packed[2 * NN];
#pragma unroll
            for (int t = 0; t < NN; t++)
            {
                const f32x2 lo = f32x2{acc[mt][t][0], acc[mt][t][1]} * w2;
                const f32x2 hi = f32x2{acc[mt][t][2], acc[mt][t][3]} * w2;
                const f32x4 tr = transpose_4x4_f32(f32x4{lo[0], lo[1], hi[0], hi[1]}, lrow, lk);
                packed[2 * t] = pack2<T>(tr[0], tr[1]);
                packed[2 * t + 1] = pack2<T>(tr[2], tr[3]);
            }
            const int p_lo = (((lk & 1) * 2) * 16 + lrow) * 4;
            const int p_hi = (((lk & 1) * 2 + 1) * 16 + lrow) * 4;
            const int t0_0 = __builtin_amdgcn_ds_bpermute(p_lo, (int)packed[0]);
            const int t0_1 = __builtin_amdgcn_ds_bpermute(p_lo, (int)packed[1]);
            const int t0_2 = __builtin_amdgcn_ds_bpermute(p_hi, (int)packed[0]);
            const int t0_3 = __builtin_amdgcn_ds_bpermute(p_hi, (int)packed[1]);
            const int t1_0 = __builtin_amdgcn_ds_bpermute(p_lo, (int)packed[2]);
            const int t1_1 = __builtin_amdgcn_ds_bpermute(p_lo, (int)packed[3]);
            const int t1_2 = __builtin_amdgcn_ds_bpermute(p_hi, (int)packed[2]);
            const int t1_3 = __builtin_amdgcn_ds_bpermute(p_hi, (int)packed[3]);
            if (tok < num_valid)
            {
                const i32x4 out4 = (lk < 2) ? i32x4{t0_0, t0_1, t0_2, t0_3} : i32x4{t1_0, t1_1, t1_2, t1_3};
                i32x4 *dst = reinterpret_cast<i32x4 *>(output + (size_t)tok * size_n + n_warp + 8 * lk);
                __builtin_nontemporal_store(out4, dst);
            }
        }
    }
}

// General A-resident NLoop Prefill GEMM2 kernel: when BM * size_k * sizeof(T) <= 64 KB,
// loads the entire BM x K tile of A into LDS once and reuses it across n_iters N-blocks
// with zero in-loop barriers and zero redundant A HBM traffic (no hardcoded K specialization).
template <typename T, int GS, W4A16Epilogue Epilogue, int BM>
__global__ void __launch_bounds__(kWarps * 64)
    __attribute__((amdgpu_waves_per_eu(4, 8))) moe_w4a16_prefill_ares_kernel(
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
    int top_k,
    int n_iters)
{
    constexpr int WARPS = kWarps;
    constexpr int NN = kNN;
    constexpr bool MUL_TOPK = Epilogue == W4A16Epilogue::DownWeighted;
    constexpr int NT = WARPS * 64;
    constexpr int NM = BM / 16;
    constexpr int CH = BK * (int)sizeof(T) / 16; // 16 chunks per 128-K step
    constexpr int STEP_CHUNKS = BM * CH;
    static_assert(BM == 64 || BM == 128, "A-resident prefill supports BM = 64 or 128");
    static_assert(Epilogue == W4A16Epilogue::DownWeighted, "A-resident prefill is for GEMM2");

    const int m_block = blockIdx.y;
    const int num_valid = size_m * top_k;
    if (m_block * BM >= num_tokens_post_pad[0] || sorted_token_ids[m_block * BM] >= num_valid)
        return;

    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int warp = __builtin_hcu_readfirstlane(tid >> 6);
    const int lrow = lane & 15;
    const int lk = lane >> 4;
    const int expert = expert_ids[m_block];
    const int m_base = m_block * BM;
    const int steps = size_k / BK; // >= 2, even

    extern __shared__ i32x4 lds_a[];

    // 1. Load entire BM x K tile of A into LDS once (zero redundant A loads across n_iters)
    const __amdgpu_buffer_rsrc_t rsrc_a = make_rsrc(input);
    const int row_chunks_k = steps * CH;
    const int total_chunks = BM * row_chunks_k;
    for (int slot = tid; slot < total_chunks; slot += NT)
    {
        const int row = slot / row_chunks_k;
        const int gc = slot % row_chunks_k;
        const int st = gc >> 4;
        const int c = gc & 15;
        const int tok = sorted_token_ids[min(m_base + row, sorted_token_lens - 1)];
        const int src = tok < num_valid ? tok / top_k : 0;
        i32x4 v = __builtin_hcu_raw_buffer_load_b128(rsrc_a, src * size_k * (int)sizeof(T) + gc * 16, 0, 0);
        if constexpr (!std::is_same_v<T, __hip_bfloat16>)
            v = permute_a_pairs(v);
        lds_a[st * STEP_CHUNKS + ((row / 16) * CH + c) * 16 + ((row & 15) ^ (c & 7))] = v;
    }

    int row_tok[NM];
    float row_w[NM];
#pragma unroll
    for (int mt = 0; mt < NM; mt++)
    {
        row_tok[mt] = sorted_token_ids[min(m_base + mt * 16 + lrow, sorted_token_lens - 1)];
        row_w[mt] = row_tok[mt] < num_valid ? topk_weights[row_tok[mt]] : 1.f;
    }

    const int groups = size_k / GS;
    const int lgrp = scale_lane_group<GS>(lk);
    const __amdgpu_buffer_rsrc_t rsrc_b = make_rsrc(qweight + (size_t)expert * size_n * (size_k / 8));
    const __amdgpu_buffer_rsrc_t rsrc_s = make_rsrc(weight_scale + (size_t)expert * size_n * groups);
    const int n_tile_stride = steps * 1024;
    const int n_block0 = blockIdx.x * n_iters;

    auto load_b_at = [&](i32x4 (&regs)[NN], int n_warp, int step) {
#pragma unroll
        for (int t = 0; t < NN; t++)
        {
            const int n_tile = (n_warp + 16 * t) >> 4;
            regs[t] = __builtin_hcu_raw_buffer_load_b128(
                rsrc_b, lane * 16, __builtin_hcu_readfirstlane(n_tile * n_tile_stride + step * 1024), 0);
        }
    };
    auto load_s2_at = [&](uint32_t (&regs)[NN], int n_warp, int step) {
#pragma unroll
        for (int t = 0; t < NN; t++)
        {
            const int off = ((n_warp + 16 * t + lrow) * groups + lgrp * steps + step) * (int)sizeof(T);
            regs[t] = (uint32_t)__builtin_hcu_raw_buffer_load_b32(rsrc_s, off, 0, 0);
        }
    };

    // Prefetch first N-tile's step 0 & 1 weights + scales while A finishes landing in LDS
    const int n_warp0 = n_block0 * kBN + warp * 16 * NN;
    i32x4 b0[NN], b1[NN];
    uint32_t s2[NN];
    load_b_at(b0, n_warp0, 0);
    load_s2_at(s2, n_warp0, 0);
    load_b_at(b1, n_warp0, 1);
    lds_barrier(); // Only barrier in the entire kernel!

    // 2. Stream n_iters N-blocks reusing A in LDS with zero barriers
    for (int ni = 0; ni < n_iters; ni++)
    {
        const int n_warp = (n_block0 + ni) * kBN + warp * 16 * NN;
        f32x4 acc[NM][NN];
#pragma unroll
        for (int mt = 0; mt < NM; mt++)
#pragma unroll
            for (int t = 0; t < NN; t++)
                acc[mt][t] = f32x4{0.f, 0.f, 0.f, 0.f};

        for (int st = 0; st < steps; st += 2)
        {
            uint32_t s2_next[NN];
            if (st + 2 < steps)
                load_s2_at(s2_next, n_warp, st + 2);
            else if (ni + 1 < n_iters)
                load_s2_at(s2_next, n_warp + kBN, 0);

#pragma unroll
            for (int k = 0; k < 2; k++)
            {
                const int cur_st = st + k;
                i32x4 (&bc)[NN] = (k == 0) ? b0 : b1;
                DeqScale ds[NN];
#pragma unroll
                for (int t = 0; t < NN; t++)
                    ds[t] = make_scale<T>((s2[t] >> (k * 16)) & 0xffffu);

                const i32x4 *a_st = lds_a + cur_st * STEP_CHUNKS;
                i32x4 a_cur[NM];
                auto load_frag = [&](int u) {
                    const int c = 4 * lk + u;
#pragma unroll
                    for (int mt = 0; mt < NM; mt++)
                        a_cur[mt] = a_st[(mt * CH + c) * 16 + (lrow ^ (c & 7))];
                };
                load_frag(0);
#pragma unroll
                for (int u = 0; u < 4; u++)
                {
#pragma unroll
                    for (int t = 0; t < NN; t++)
                    {
                        const i32x4 b = dequant8<T>((uint32_t)bc[t][u], ds[t]);
                        const i32x2 bv0 = {b[0], b[1]}, bv1 = {b[2], b[3]};
#pragma unroll
                        for (int mt = 0; mt < NM; mt++)
                        {
                            const i32x2 av0 = {a_cur[mt][0], a_cur[mt][1]};
                            const i32x2 av1 = {a_cur[mt][2], a_cur[mt][3]};
                            acc[mt][t] = mmac<T>(av0, bv0, acc[mt][t]);
                            acc[mt][t] = mmac<T>(av1, bv1, acc[mt][t]);
                        }
                    }
                    if (u < 3)
                        load_frag(u + 1);
                }

                // Prefetch next B step (or next N-block's step 0/1 to hide behind epilogue!)
                if (cur_st + 2 < steps)
                    load_b_at(bc, n_warp, cur_st + 2);
                else if (ni + 1 < n_iters)
                    load_b_at(bc, n_warp + kBN, cur_st + 2 - steps);
            }
#pragma unroll
            for (int t = 0; t < NN; t++)
                s2[t] = s2_next[t];
        }

        // Epilogue: 4x4 butterfly transpose + 16B coalesced non-temporal store
        const int p_lo = (((lk & 1) * 2) * 16 + lrow) * 4;
        const int p_hi = (((lk & 1) * 2 + 1) * 16 + lrow) * 4;
#pragma unroll
        for (int mt = 0; mt < NM; mt++)
        {
            const int tok = row_tok[mt];
            const float w = MUL_TOPK ? row_w[mt] : 1.f;
            const f32x2 w2 = {w, w};
            uint32_t packed[2 * NN];
#pragma unroll
            for (int t = 0; t < NN; t++)
            {
                const f32x2 lo = f32x2{acc[mt][t][0], acc[mt][t][1]} * w2;
                const f32x2 hi = f32x2{acc[mt][t][2], acc[mt][t][3]} * w2;
                const f32x4 tr = transpose_4x4_f32(f32x4{lo[0], lo[1], hi[0], hi[1]}, lrow, lk);
                packed[2 * t] = pack2<T>(tr[0], tr[1]);
                packed[2 * t + 1] = pack2<T>(tr[2], tr[3]);
            }
            const int t0_0 = __builtin_amdgcn_ds_bpermute(p_lo, (int)packed[0]);
            const int t0_1 = __builtin_amdgcn_ds_bpermute(p_lo, (int)packed[1]);
            const int t0_2 = __builtin_amdgcn_ds_bpermute(p_hi, (int)packed[0]);
            const int t0_3 = __builtin_amdgcn_ds_bpermute(p_hi, (int)packed[1]);
            const int t1_0 = __builtin_amdgcn_ds_bpermute(p_lo, (int)packed[2]);
            const int t1_1 = __builtin_amdgcn_ds_bpermute(p_lo, (int)packed[3]);
            const int t1_2 = __builtin_amdgcn_ds_bpermute(p_hi, (int)packed[2]);
            const int t1_3 = __builtin_amdgcn_ds_bpermute(p_hi, (int)packed[3]);
            if (tok < num_valid)
            {
                const i32x4 out4 = (lk < 2) ? i32x4{t0_0, t0_1, t0_2, t0_3} : i32x4{t1_0, t1_1, t1_2, t1_3};
                i32x4 *dst = reinterpret_cast<i32x4 *>(output + (size_t)tok * size_n + n_warp + 8 * lk);
                __builtin_nontemporal_store(out4, dst);
            }
        }
    }
}

} // namespace w4a16_prefill

template <typename T, int GS, W4A16Epilogue Epilogue, int BM>
void launch_moe_w4a16_prefill(const GemmParams_w4a16<T> &p)
{
    constexpr bool GEMM2 = Epilogue == W4A16Epilogue::DownWeighted;
    TORCH_CHECK(p.size_k > 0 && p.size_k % (2 * w4a16_common::BK) == 0,
                "moe_w4a16 prefill: size_k=", p.size_k, " must be a positive multiple of ", 2 * w4a16_common::BK);
    TORCH_CHECK(p.size_n > 0 && p.size_n % w4a16_prefill::kBN == 0,
                "moe_w4a16 prefill: size_n=", p.size_n, " must be a positive multiple of ", w4a16_prefill::kBN);
    if constexpr (GEMM2)
        TORCH_CHECK(p.topk_weights != nullptr, "moe_w4a16 prefill gemm2 needs topk_weights");

    const int num_m_blocks = DIVIDE(static_cast<int>(p.sorted_token_lens), BM);
    if (num_m_blocks == 0)
        return;
    const int n_blocks = p.size_n / w4a16_prefill::kBN;
    dim3 block(w4a16_prefill::kWarps * 64, 1, 1);
    const hipStream_t stream = at::cuda::getCurrentHIPStream();

    if constexpr (GEMM2)
    {
        // Keep A-resident LDS <= 32 KB so occupancy stays at 2 blocks/CU (16 waves/CU).
        const int ares_lds = BM * static_cast<int>(p.size_k) * (int)sizeof(T);
        if (ares_lds <= 32768 && n_blocks >= 2 && (n_blocks % 2 == 0))
        {
            // Choose largest n_iters in {8, 4, 2} that still saturates all CUs cleanly.
            int n_iters = 2;
            if ((n_blocks % 8 == 0) && (n_blocks / 8) * num_m_blocks >= 288)
                n_iters = 8;
            else if ((n_blocks % 4 == 0) && (n_blocks / 4) * num_m_blocks >= 288)
                n_iters = 4;
            dim3 grid(n_blocks / n_iters, num_m_blocks, 1);
            w4a16_prefill::moe_w4a16_prefill_ares_kernel<T, GS, Epilogue, BM><<<grid, block, ares_lds, stream>>>(
                p.ptr_A, p.ptr_B0, p.ptr_C, p.ptr_B_scale, p.topk_weights, p.sorted_token_ids, p.expert_ids,
                p.num_tokens_post_pad_ptr, p.size_m, p.size_n, p.size_k, p.sorted_token_lens, p.top_k, n_iters);
            return;
        }
    }

    const int lds_bytes = 2 * BM * (w4a16_common::BK / 2) * (int)sizeof(T);
    dim3 grid(n_blocks, num_m_blocks, 1);
    w4a16_prefill::moe_w4a16_prefill_kernel<T, GS, Epilogue, BM><<<grid, block, lds_bytes, stream>>>(
        p.ptr_A, p.ptr_B0, p.ptr_C, p.ptr_B_scale, GEMM2 ? p.topk_weights : nullptr, p.sorted_token_ids, p.expert_ids,
        p.num_tokens_post_pad_ptr, p.size_m, p.size_n, p.size_k, p.sorted_token_lens, p.top_k);
}
