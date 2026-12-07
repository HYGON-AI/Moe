// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
//
// W4A16 MoE decode GEMM (gemm1 = gate/up, gemm2 = down) for small M: few tokens per routing
// block, so the kernel streams B and is bound by the B loads and dequant VALU, not by MMAC.
//
// Generalized over arbitrary K (positive multiple of KW * 128) with 4-step double-buffered
// scale prefetching, eliminating compile-time ReduceK specialization.
#pragma once

#include "moe_w4a16_common.h"

namespace w4a16_decode
{

using namespace w4a16_common;

template <int BM, int BN>
struct Tile
{
    static_assert(BM > 0 && BM % 16 == 0, "invalid W4A16 decode row tile");
    static_assert(BN == 64 || BN == 128 || BN == 256, "unsupported W4A16 decode column tile");
    static constexpr int NM = BM / 16;
    static constexpr int NN = 2;
    static constexpr int WN = BN / (NN * 16);
    static constexpr int KW = BN == 64 ? 2 : 1;
    static constexpr int PD = 2; // B prefetch depth (in 128-K steps)
    static constexpr int Threads = WN * KW * 64;
};

template <typename T, int GS, W4A16Epilogue Epilogue, int BM, int BN>
__global__ void __launch_bounds__((Tile<BM, BN>::Threads)) moe_w4a16_decode_kernel(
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
    using Config = Tile<BM, BN>;
    constexpr int NM = Config::NM, NN = Config::NN, WN = Config::WN, KW = Config::KW, PD = Config::PD;
    constexpr bool GEMM2 = Epilogue == W4A16Epilogue::DownWeighted;
    constexpr bool SILU = Epilogue == W4A16Epilogue::UpSilu;
    constexpr bool POST = GS == 128;
    constexpr int NT = Config::Threads;
    constexpr int NH = SILU ? NN / 2 : NN;      // output tiles of a warp
    constexpr int BNB = BN;                     // B rows of the block
    constexpr int BNO = WN * NH * 16;           // output columns of the block
    constexpr int CH = BK * (int)sizeof(T) / 16; // 16-byte A chunks per row and K step
    constexpr int SLAB = BM * CH;               // one K step of the block's rows
    constexpr int STAGE = KW * SLAB;            // one LDS stage: the KW slabs of a pipeline step
    constexpr int A_LOADS = (STAGE + NT - 1) / NT;
    constexpr int PST = BNB + 16;               // row stride of the fp32 partial tile in LDS
    // A in (0,4),(1,5),(2,6),(3,7) order: fp16 dequant, and the raw 16-bit pairs of POST
    constexpr bool PERM_A = POST || !std::is_same_v<T, __hip_bfloat16>;
    static_assert(GS == 32 || GS == 128, "W4A16 group size along K");
    static_assert(CH == 16 && NN >= 1 && (!SILU || NN % 2 == 0) && PD == 2, "tile shape");
    static_assert(BNO % 8 == 0, "16-byte output chunks");

    const int m_block = blockIdx.y;
    const int num_valid = size_m * top_k;
    if (m_block * BM >= num_tokens_post_pad[0] || sorted_token_ids[m_block * BM] >= num_valid)
        return;
    const int expert = expert_ids[m_block];

    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int warp = __builtin_hcu_readfirstlane(tid >> 6);
    const int wn = warp % WN;
    const int wk = warp / WN;
    const int lrow = lane & 15;
    const int lk = lane >> 4;
    const int m_base = m_block * BM;

    auto row_tok = [&](int row) -> int {
        return sorted_token_ids[min(m_base + row, sorted_token_lens - 1)];
    };
    const int steps = size_k / BK;
    const int spw = steps / KW;
    const int step0 = wk * spw;

    extern __shared__ i32x4 lds_a[];

    // ---- A gather: stage chunk i * NT + tid = slab w (K step w * spw + s), row, chunk c ---------
    const __amdgpu_buffer_rsrc_t rsrc_a = make_rsrc(input);
    int a_off[A_LOADS];
    int a_lds[A_LOADS];
#pragma unroll
    for (int i = 0; i < A_LOADS; i++)
    {
        const int slot = min(i * NT + tid, STAGE - 1);
        const int w = slot / SLAB;
        const int row = (slot % SLAB) / CH;
        const int c = slot % CH;
        const int tok = row_tok(row);
        const int src = tok < num_valid ? tok / top_k : 0;
        a_off[i] = src * size_k * (int)sizeof(T) + w * spw * BK * (int)sizeof(T) + c * 16;
        a_lds[i] = w * SLAB + ((row / 16) * CH + c) * 16 + ((row & 15) ^ a_swz<OPT_SWZ, CH>(c));
    }
    auto load_a = [&](i32x4 (&regs)[A_LOADS], int s) {
#pragma unroll
        for (int i = 0; i < A_LOADS; i++)
            if (A_LOADS * NT == STAGE || i * NT + tid < STAGE)
                regs[i] = __builtin_hcu_raw_buffer_load_b128(rsrc_a, a_off[i] + s * BK * (int)sizeof(T), 0, 0);
    };
    auto store_a = [&](const i32x4 (&regs)[A_LOADS], int stage) {
#pragma unroll
        for (int i = 0; i < A_LOADS; i++)
        {
            if (A_LOADS * NT == STAGE || i * NT + tid < STAGE)
            {
                i32x4 v = regs[i];
                if constexpr (PERM_A)
                    v = permute_a_pairs(v);
                lds_a[stage * STAGE + a_lds[i]] = v;
            }
        }
    };

    // ---- B / scales: N-tile-major pre-shuffled layout [E, N/16, K/128, 4(lk), 16(lrow), 4(u)] ---
    const int groups = size_k / GS;
    const __amdgpu_buffer_rsrc_t rsrc_b = make_rsrc(qweight + (size_t)expert * size_n * (size_k / 8));
    const __amdgpu_buffer_rsrc_t rsrc_s = make_rsrc(weight_scale + (size_t)expert * size_n * groups);
    const int n_tile_stride = steps * 1024;
    const int up_rows = SILU ? size_n / 2 : 0;
    const int n_warp = blockIdx.x * BNO + wn * NH * 16;
    auto wcol = [&](int t, int j) { return n_warp + 16 * (t % NH) + j + (t >= NH ? up_rows : 0); };

    auto load_b = [&](i32x4 (&regs)[NN], int step) {
#pragma unroll
        for (int t = 0; t < NN; t++)
        {
            const int n_tile = (n_warp + 16 * (t % NH) + (t >= NH ? up_rows : 0)) >> 4;
            regs[t] = __builtin_hcu_raw_buffer_load_b128(
                rsrc_b, lane * 16, __builtin_hcu_readfirstlane(n_tile * n_tile_stride + step * 1024), 0);
        }
    };

    // 4-step scale loads (b64 in steady state, b16/b32 for tail): zero dynamic VGPR indexing.
    const int lgrp = scale_lane_group<GS>(lk);
    auto load_s4 = [&](u32x2 (&dst)[NN], int s_base) {
#pragma unroll
        for (int t = 0; t < NN; t++)
        {
            const int off = (wcol(t, lrow) * groups + lgrp * steps + step0 + s_base) * (int)sizeof(T);
            dst[t] = __builtin_bit_cast(u32x2, __builtin_hcu_raw_buffer_load_b64(rsrc_s, off, 0, 0));
        }
    };
    auto load_s_tail = [&](u32x2 (&dst)[NN], int s_base, int rem) {
#pragma unroll
        for (int t = 0; t < NN; t++)
        {
            const int off = (wcol(t, lrow) * groups + lgrp * steps + step0 + s_base) * (int)sizeof(T);
            if (rem >= 2)
            {
                dst[t][0] = (uint32_t)__builtin_hcu_raw_buffer_load_b32(rsrc_s, off, 0, 0);
                dst[t][1] = rem == 3
                    ? (uint32_t)__builtin_hcu_raw_buffer_load_b16(rsrc_s, off + 4, 0, 0)
                    : 0u;
            }
            else
            {
                dst[t][0] = (uint32_t)__builtin_hcu_raw_buffer_load_b16(rsrc_s, off, 0, 0);
                dst[t][1] = 0u;
            }
        }
    };

    // ---- one K step -----------------------------------------------------------------------------
    f32x4 acc[NM][NN];
#pragma unroll
    for (int mt = 0; mt < NM; mt++)
#pragma unroll
        for (int t = 0; t < NN; t++)
            acc[mt][t] = f32x4{0.f, 0.f, 0.f, 0.f};
    f32x4 zq = {0.f, 0.f, 0.f, 0.f};
    asm volatile("" : "+v"(zq));

    auto compute = [&](int stage, const i32x4 (&breg)[NN], const u32x2 (&sc)[NN], int k) {
        const i32x4 *a_stage = lds_a + stage * STAGE + wk * SLAB;
        i32x4 a[NM][4];
#pragma unroll
        for (int mt = 0; mt < NM; mt++)
#pragma unroll
            for (int u = 0; u < 4; u++)
            {
                const int c = 4 * lk + u;
                a[mt][u] = a_stage[(mt * CH + c) * 16 + (lrow ^ a_swz<OPT_SWZ, CH>(c))];
            }
        if constexpr (POST)
        {
            const i32x2 nb = {(int)neg_bias2<T>(), (int)neg_bias2<T>()};
            f32x4 rs[NM];
#pragma unroll
            for (int mt = 0; mt < NM; mt++)
            {
                rs[mt] = zq;
#pragma unroll
                for (int u = 0; u < 4; u++)
                {
                    rs[mt] = mmac<T>(nb, i32x2{a[mt][u][0], a[mt][u][1]}, rs[mt]);
                    rs[mt] = mmac<T>(nb, i32x2{a[mt][u][2], a[mt][u][3]}, rs[mt]);
                }
            }
#pragma unroll
            for (int t = 0; t < NN; t++)
            {
                const uint32_t sword = (k < 2) ? sc[t][0] : sc[t][1];
                const uint32_t sbits = (sword >> ((k & 1) * 16)) & 0xffffu;
                const float s_val = scale_f32<T>(sbits);
                const f32x2 s2 = {s_val, s_val};
                f32x4 p[NM];
#pragma unroll
                for (int mt = 0; mt < NM; mt++)
                    p[mt] = rs[mt];
#pragma unroll
                for (int u = 0; u < 4; u++)
                {
                    const i32x4 b = dequant8_raw<T>((uint32_t)breg[t][u]);
#pragma unroll
                    for (int mt = 0; mt < NM; mt++)
                    {
                        p[mt] = mmac<T>(i32x2{b[0], b[1]}, i32x2{a[mt][u][0], a[mt][u][1]}, p[mt]);
                        p[mt] = mmac<T>(i32x2{b[2], b[3]}, i32x2{a[mt][u][2], a[mt][u][3]}, p[mt]);
                    }
                }
#pragma unroll
                for (int mt = 0; mt < NM; mt++)
                {
                    const f32x2 lo = __builtin_elementwise_fma(f32x2{p[mt][0], p[mt][1]}, s2, f32x2{acc[mt][t][0], acc[mt][t][1]});
                    const f32x2 hi = __builtin_elementwise_fma(f32x2{p[mt][2], p[mt][3]}, s2, f32x2{acc[mt][t][2], acc[mt][t][3]});
                    acc[mt][t] = f32x4{lo[0], lo[1], hi[0], hi[1]};
                }
            }
        }
        else
        {
#pragma unroll
            for (int t = 0; t < NN; t++)
            {
                const uint32_t sword = (k < 2) ? sc[t][0] : sc[t][1];
                const uint32_t sbits = (sword >> ((k & 1) * 16)) & 0xffffu;
                const DeqScale ds = make_scale<T>(sbits);
#pragma unroll
                for (int u = 0; u < 4; u++)
                {
                    const i32x4 b = dequant8<T>((uint32_t)breg[t][u], ds);
#pragma unroll
                    for (int mt = 0; mt < NM; mt++)
                    {
                        acc[mt][t] = mmac<T>(i32x2{b[0], b[1]}, i32x2{a[mt][u][0], a[mt][u][1]}, acc[mt][t]);
                        acc[mt][t] = mmac<T>(i32x2{b[2], b[3]}, i32x2{a[mt][u][2], a[mt][u][3]}, acc[mt][t]);
                    }
                }
            }
        }
    };

    // ---- pipeline: branchless 4-step unrolled main loop + constant-indexed tail -----------------
    const int n4 = spw & ~3;
    const int rem = spw & 3;
    i32x4 areg[A_LOADS];
    i32x4 b0[NN], b1[NN];
    u32x2 sc[NN], sc_next[NN];

    load_a(areg, 0);
    load_b(b0, step0 + 0);
    if (n4 > 0)
        load_s4(sc, 0);
    else
        load_s_tail(sc, 0, rem);
    load_b(b1, step0 + min(1, spw - 1));
    store_a(areg, 0);
    load_a(areg, min(1, spw - 1));
    lds_barrier();

    for (int s = 0; s < n4; s += 4)
    {
        load_s4(sc_next, min(s + 4, n4 - 4));
        // Keep 2-step branchless inner loop so LLVM keeps VGPRs at ~88 (4 blocks/CU) without
        // introducing a parity branch merge or register bloat from 4-step flattening.
#pragma unroll 1
        for (int k = 0; k < 4; k += 2)
        {
            const int st0 = s + k;
            compute(0, b0, sc, k);
            load_b(b0, step0 + min(st0 + 2, spw - 1));
            store_a(areg, 1);
            load_a(areg, min(st0 + 2, spw - 1));
            lds_barrier();
            const int st1 = st0 + 1;
            compute(1, b1, sc, k + 1);
            load_b(b1, step0 + min(st1 + 2, spw - 1));
            store_a(areg, 0);
            load_a(areg, min(st1 + 2, spw - 1));
            lds_barrier();
        }
#pragma unroll
        for (int t = 0; t < NN; t++)
            sc[t] = sc_next[t];
    }

    if (rem > 0)
    {
        if (n4 > 0)
            load_s_tail(sc, n4, rem);
        compute(0, b0, sc, 0);
        if (rem >= 2)
        {
            store_a(areg, 1);
            if (rem == 3)
            {
                load_b(b0, step0 + n4 + 2);
                load_a(areg, n4 + 2);
            }
            lds_barrier();
            compute(1, b1, sc, 1);
            if (rem == 3)
            {
                store_a(areg, 0);
                lds_barrier();
                compute(0, b0, sc, 2);
            }
        }
    }

    // ---- partial tiles of the KW warps -> LDS, then 16-byte output stores -----------------------
    lds_barrier();
    float *part = reinterpret_cast<float *>(lds_a);
#pragma unroll
    for (int mt = 0; mt < NM; mt++)
#pragma unroll
        for (int t = 0; t < NN; t++)
#pragma unroll
            for (int r = 0; r < 4; r++)
                part[(wk * BM + mt * 16 + 4 * r + lk) * PST + wn * NN * 16 + t * 16 + lrow] = acc[mt][t][r];
    lds_barrier();

    const int n_out = SILU ? size_n / 2 : size_n;
    for (int e = tid; e < BM * BNO / 8; e += NT)
    {
        const int row = e / (BNO / 8);
        const int cc = (e % (BNO / 8)) * 8;
        const int tok = row_tok(row);
        if (tok >= num_valid)
            continue;
        const int w = cc / (NH * 16);
        const int slot = w * NN * 16 + cc % (NH * 16);
        f32x4 g0 = {0.f, 0.f, 0.f, 0.f}, g1 = g0, u0 = g0, u1 = g0;
#pragma unroll
        for (int k = 0; k < KW; k++)
        {
            const f32x4 *src = reinterpret_cast<const f32x4 *>(part + (k * BM + row) * PST + slot);
            g0 += src[0];
            g1 += src[1];
            if constexpr (SILU)
            {
                u0 += src[NH * 4];
                u1 += src[NH * 4 + 1];
            }
        }
        float v[8] = {g0[0], g0[1], g0[2], g0[3], g1[0], g1[1], g1[2], g1[3]};
        if constexpr (SILU)
        {
            const float up[8] = {u0[0], u0[1], u0[2], u0[3], u1[0], u1[1], u1[2], u1[3]};
#pragma unroll
            for (int i = 0; i < 8; i += 2)
            {
                const f32x2 r = silu_mul2<T>(f32x2{v[i], v[i + 1]}, f32x2{up[i], up[i + 1]});
                v[i] = r[0];
                v[i + 1] = r[1];
            }
        }
        if constexpr (GEMM2)
        {
            const float wt = topk_weights[tok];
#pragma unroll
            for (int i = 0; i < 8; i++)
                v[i] *= wt;
        }
        const i32x4 o = {(int)pack2<T>(v[0], v[1]), (int)pack2<T>(v[2], v[3]),
                         (int)pack2<T>(v[4], v[5]), (int)pack2<T>(v[6], v[7])};
        *reinterpret_cast<i32x4 *>(output + (size_t)tok * n_out + blockIdx.x * BNO + cc) = o;
    }
}

} // namespace w4a16_decode

template <typename T, int GS, W4A16Epilogue Epilogue, int BM, int BN>
void launch_moe_w4a16_decode(const GemmParams_w4a16<T> &p)
{
    using Config = w4a16_decode::Tile<BM, BN>;
    constexpr int KW = Config::KW, BK = w4a16_common::BK;
    constexpr bool GEMM2 = Epilogue == W4A16Epilogue::DownWeighted;
    constexpr bool SILU = Epilogue == W4A16Epilogue::UpSilu;
    constexpr int BNO = SILU ? BN / 2 : BN;
    const int n_out = SILU ? p.size_n / 2 : p.size_n;
    TORCH_CHECK(p.size_n > 0 && p.size_n % BN == 0,
                "moe_w4a16 decode: size_n=", p.size_n, " must be a positive multiple of ", BN);
    TORCH_CHECK(p.size_k > 0 && p.size_k % (KW * BK) == 0,
                "moe_w4a16 decode: size_k=", p.size_k, " must be a positive multiple of ", KW * BK);
    TORCH_CHECK(!GEMM2 || p.topk_weights != nullptr, "moe_w4a16 decode gemm2 needs topk_weights");
    constexpr int lds_bytes = std::max(2 * KW * BM * BK * (int)sizeof(T), KW * BM * (BN + 16) * 4);
    static_assert(lds_bytes <= 65536, "moe_w4a16 decode: LDS (A stages / split-K partials) above 64 KB");
    const int64_t capacity = (static_cast<int64_t>(p.sorted_token_lens) + BM - 1) / BM;
    const int m_blocks = std::min(static_cast<int64_t>(p.size_m) * p.top_k, capacity);
    if (m_blocks == 0)
        return;
    dim3 grid(n_out / BNO, m_blocks, 1);
    dim3 block(Config::Threads, 1, 1);
    const hipStream_t stream = at::cuda::getCurrentHIPStream();
    w4a16_decode::moe_w4a16_decode_kernel<T, GS, Epilogue, BM, BN><<<grid, block, lds_bytes, stream>>>(
        p.ptr_A, p.ptr_B0, p.ptr_C, p.ptr_B_scale, GEMM2 ? p.topk_weights : nullptr, p.sorted_token_ids, p.expert_ids,
        p.num_tokens_post_pad_ptr, p.size_m, p.size_n, p.size_k, p.sorted_token_lens, p.top_k);
}
