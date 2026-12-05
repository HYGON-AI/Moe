// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
//
// W4A16 MoE mode registry: single source of truth for:
//   - family=0 (Decode):            generalized K, BM in {16, 32}, sorting=1
//   - family=1 (Prefill Stream):    general StreamHalfK, BM in {64, 128}, BN=256, sorting=1
//   - family=3 (Prefill WASP):      BM in {64, 128, 256}, BN=256, sorting=0 (CK) & sorting=1 (moe_align)
//
// Legacy decode kernels (moe_w4a16_opt.h) and specialized kernels (g2_bstat, Resident-A,
// ReduceK dispatch) are excluded from compilation and mode selection.
#pragma once

#include "moe_w4a16_common.h"

template <typename T, int GS, W4A16Epilogue Epilogue, int BM, int BN>
void launch_moe_w4a16_decode(const GemmParams_w4a16<T> &params);

template <typename T, int GS, W4A16Epilogue Epilogue, int BM>
void launch_moe_w4a16_prefill(const GemmParams_w4a16<T> &params);

template <typename T, int GS, W4A16Epilogue Epilogue, int BlockM, int WavesM, bool CkSorting>
void launch_moe_w4a16_wasp(const GemmParams_w4a16<T> &params);

// ============================================================================
// Decode Mode Tables (family = 0, sorting = 1 moe_align)
// ============================================================================

template <typename T, int GS>
constexpr W4A16Mode<T> w4a16_gemm1_decode[] = {
    // BM = 16, BN = 64
    {encode_moe_channel_mode(1, 1, 0, 16, 101), 0,
     &launch_moe_w4a16_decode<T, GS, W4A16Epilogue::Up, 16, 64>},
    {encode_moe_channel_mode(1, 1, 0, 16, 201), encode_moe_channel_mode(1, 1, 0, 16, 101),
     &launch_moe_w4a16_decode<T, GS, W4A16Epilogue::UpSilu, 16, 64>},
    // BM = 32, BN = 128
    {encode_moe_channel_mode(1, 1, 0, 32, 102), 0,
     &launch_moe_w4a16_decode<T, GS, W4A16Epilogue::Up, 32, 128>},
    {encode_moe_channel_mode(1, 1, 0, 32, 202), encode_moe_channel_mode(1, 1, 0, 32, 102),
     &launch_moe_w4a16_decode<T, GS, W4A16Epilogue::UpSilu, 32, 128>},
};

template <typename T, int GS>
constexpr W4A16Mode<T> w4a16_gemm2_decode[] = {
    // BM = 16
    {encode_moe_channel_mode(2, 1, 0, 16, 101), 0,
     &launch_moe_w4a16_decode<T, GS, W4A16Epilogue::DownWeighted, 16, 128>},
    {encode_moe_channel_mode(2, 1, 0, 16, 102), 0,
     &launch_moe_w4a16_decode<T, GS, W4A16Epilogue::DownWeighted, 16, 256>},
    // BM = 32
    {encode_moe_channel_mode(2, 1, 0, 32, 101), 0,
     &launch_moe_w4a16_decode<T, GS, W4A16Epilogue::DownWeighted, 32, 128>},
    {encode_moe_channel_mode(2, 1, 0, 32, 102), 0,
     &launch_moe_w4a16_decode<T, GS, W4A16Epilogue::DownWeighted, 32, 256>},
};

// ============================================================================
// Prefill StreamHalfK Mode Tables (family = 1, sorting = 1 moe_align)
// ============================================================================

template <typename T, int GS>
constexpr W4A16Mode<T> w4a16_gemm1_prefill[] = {
    // BM = 64, BN = 256
    {encode_moe_channel_mode(1, 1, 1, 64, 101), 0,
     &launch_moe_w4a16_prefill<T, GS, W4A16Epilogue::Up, 64>},
    {encode_moe_channel_mode(1, 1, 1, 64, 201), encode_moe_channel_mode(1, 1, 1, 64, 101),
     &launch_moe_w4a16_prefill<T, GS, W4A16Epilogue::UpSilu, 64>},
    // BM = 128, BN = 256
    {encode_moe_channel_mode(1, 1, 1, 128, 101), 0,
     &launch_moe_w4a16_prefill<T, GS, W4A16Epilogue::Up, 128>},
    {encode_moe_channel_mode(1, 1, 1, 128, 201), encode_moe_channel_mode(1, 1, 1, 128, 101),
     &launch_moe_w4a16_prefill<T, GS, W4A16Epilogue::UpSilu, 128>},
};

template <typename T, int GS>
constexpr W4A16Mode<T> w4a16_gemm2_prefill[] = {
    {encode_moe_channel_mode(2, 1, 1, 64, 101), 0,
     &launch_moe_w4a16_prefill<T, GS, W4A16Epilogue::DownWeighted, 64>},
    {encode_moe_channel_mode(2, 1, 1, 128, 101), 0,
     &launch_moe_w4a16_prefill<T, GS, W4A16Epilogue::DownWeighted, 128>},
};

// ============================================================================
// Prefill WASP Mode Tables (family = 3, sorting = 0 CK & sorting = 1 moe_align)
// ============================================================================

#define W4A16_WASP_G1_ENTRY(SORTING, BM)                                                                   \
    {encode_moe_channel_mode(1, SORTING, 3, BM, 101), 0,                                                   \
     &launch_moe_w4a16_wasp<T, GS, W4A16Epilogue::Up, BM, 1, (SORTING) == 0>},                             \
    {encode_moe_channel_mode(1, SORTING, 3, BM, 201),                                                      \
     encode_moe_channel_mode(1, SORTING, 3, BM, 101),                                                      \
     &launch_moe_w4a16_wasp<T, GS, W4A16Epilogue::UpSilu, BM, 1, (SORTING) == 0>}

#define W4A16_WASP_G2_ENTRY(SORTING, BM)                                                                   \
    {encode_moe_channel_mode(2, SORTING, 3, BM, 101), 0,                                                   \
     &launch_moe_w4a16_wasp<T, GS, W4A16Epilogue::DownWeighted, BM, 1, (SORTING) == 0>}

template <typename T, int GS>
constexpr W4A16Mode<T> w4a16_gemm1_wasp[] = {
    // sorting = 0 (native CK sorting)
    W4A16_WASP_G1_ENTRY(0, 64),
    W4A16_WASP_G1_ENTRY(0, 128),
    W4A16_WASP_G1_ENTRY(0, 256),
    // sorting = 1 (moe_align)
    W4A16_WASP_G1_ENTRY(1, 64),
    W4A16_WASP_G1_ENTRY(1, 128),
    W4A16_WASP_G1_ENTRY(1, 256),
};

template <typename T, int GS>
constexpr W4A16Mode<T> w4a16_gemm2_wasp[] = {
    // sorting = 0 (native CK sorting)
    W4A16_WASP_G2_ENTRY(0, 64),
    W4A16_WASP_G2_ENTRY(0, 128),
    W4A16_WASP_G2_ENTRY(0, 256),
    // sorting = 1 (moe_align)
    W4A16_WASP_G2_ENTRY(1, 64),
    W4A16_WASP_G2_ENTRY(1, 128),
    W4A16_WASP_G2_ENTRY(1, 256),
};

#undef W4A16_WASP_G1_ENTRY
#undef W4A16_WASP_G2_ENTRY

template <typename T, size_t N>
const W4A16Mode<T> *find_w4a16_mode_exact(const W4A16Mode<T> (&table)[N], int mode_id)
{
    for (size_t i = 0; i < N; ++i)
    {
        if (table[i].id == mode_id)
            return &table[i];
    }
    return nullptr;
}
