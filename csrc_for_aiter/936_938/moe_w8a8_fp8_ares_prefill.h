// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
//
// Generalized A-Resident NLoop MoE W8A8 FP8 Prefill GEMM2 Kernel.
//
// Dispatched automatically inside `launch_moe_w8a8_fp8_wasp` when:
//   - FirstStage == false (GEMM2), WavesM == 1, BlockM in {64, 128}
//   - BlockM * size_k + 2 * BlockM * sizeof(int32_t) <= 32768 (<= 32 KB LDS -> 2 blocks/CU)
//   - size_k >= 128 && size_k % 128 == 0, size_n >= 512 && size_n % 512 == 0
//
// No hardcoded K specialization and no new mode IDs:
//   1. Loads the entire BM x K FP8 activation tile + per-row (scale_a * topk_weight, route)
//      metadata into LDS once (8-way XOR swizzle for A, zero bank conflicts, ONE barrier).
//   2. Loops over n_iters in {2, 4, 8} N-blocks (256 cols each, 8 warps = 32 cols/warp)
//      with zero in-loop barriers and zero global metadata loads in epilogue.
//   3. 4x4 in-register butterfly transpose merges 4B outputs into coalesced 16B
//      non-temporal (`slc`) stores to protect L2 weight residency.
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <type_traits>

namespace moe_c_w8a8_fp8_wasp {

constexpr int kAresWarps    = 8;
constexpr int kAresThreads  = kAresWarps * 64; // 512 threads, 2 blocks/CU
constexpr int kAresBlockN   = 256;
constexpr int kAresWaveN    = kAresBlockN / kAresWarps; // 32 cols/warp (1 Marlin pair32)
constexpr int kAresStageK   = 128;

// 4x4 in-register butterfly transpose across 4 consecutive lanes (lane_id & 3):
// Input:  lane g holds (p0, p1, p2, p3) = (M[0,g], M[1,g], M[2,g], M[3,g])
// Output: lane g holds (M[g,0], M[g,1], M[g,2], M[g,3]) as 16B i32x4_t.
__device__ __forceinline__ i32x4_t transpose_4x4_u32(
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3, int lane_id) {
    const int g = lane_id & 3;
    const int peer1 = (lane_id ^ 1) * 4;
    const int peer2 = (lane_id ^ 2) * 4;

    const uint32_t s01 = (g & 1) ? p0 : p1;
    const uint32_t r01 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(peer1, static_cast<int>(s01)));
    const uint32_t t0  = (g & 1) ? r01 : p0;
    const uint32_t t1  = (g & 1) ? p1  : r01;

    const uint32_t s23 = (g & 1) ? p2 : p3;
    const uint32_t r23 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(peer1, static_cast<int>(s23)));
    const uint32_t t2  = (g & 1) ? r23 : p2;
    const uint32_t t3  = (g & 1) ? p3  : r23;

    const uint32_t u0 = (g & 2) ? t0 : t2;
    const uint32_t u1 = (g & 2) ? t1 : t3;
    const uint32_t v0 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(peer2, static_cast<int>(u0)));
    const uint32_t v1 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(peer2, static_cast<int>(u1)));

    const int o0 = static_cast<int>((g & 2) ? v0 : t0);
    const int o1 = static_cast<int>((g & 2) ? v1 : t1);
    const int o2 = static_cast<int>((g & 2) ? t2 : v0);
    const int o3 = static_cast<int>((g & 2) ? t3 : v1);
    return i32x4_t{o0, o1, o2, o3};
}

template<bool CkSorting, typename OutT, bool UseBufferStore, int BlockM>
__global__ void __launch_bounds__(kAresThreads, 2)
__attribute__((amdgpu_waves_per_eu(4, 8)))
moe_w8a8_fp8_ares_gemm2_kernel(MoeWaspParams<false, CkSorting> params, int n_iters) {
    static_assert(BlockM == 64 || BlockM == 128, "A-resident FP8 GEMM2 supports BM=64 or 128");
    static_assert(sizeof(OutT) == 2, "Output must be BF16 or FP16");

    constexpr int kSubTilesM  = BlockM / 16; // 4 or 8
    constexpr int kStageBytes = BlockM * kAresStageK; // 8 KB (BM=64) or 16 KB (BM=128)

    const int block_m_idx = static_cast<int>(blockIdx.y);
    const int sorted_row0 = block_m_idx * BlockM;
    if (sorted_row0 >= params.num_tokens_post_pad[0]) {
        return;
    }

    const int n_block0   = static_cast<int>(blockIdx.x) * n_iters;
    const int block_col0 = n_block0 * kAresBlockN;
    const int expert_id  = __builtin_hcu_readfirstlane(params.expert_ids[block_m_idx]);

    if (expert_id < 0) {
        auto* output = reinterpret_cast<OutT*>(params.d_ptr);
        const int total_cols = n_iters * kAresBlockN;
        for (int i = threadIdx.x * 4; i < BlockM * total_cols; i += kAresThreads * 4) {
            const int route = resolve_routed_row(params, sorted_row0 + i / total_cols);
            if (route >= 0) {
                const int64_t offset = static_cast<int64_t>(route) * params.d_stride
                                     + block_col0 + (i % total_cols);
                *reinterpret_cast<uint64_t*>(output + offset) = 0;
            }
        }
        return;
    }

    const int tid      = threadIdx.x;
    const int wave_id  = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane_id  = tid & 63;
    const int lane_row = lane_id & 15;
    const int lane_kg  = lane_id >> 4;
    const int steps    = params.k / kAresStageK; // >= 1
    const int N        = params.n;
    const int lda      = params.a_stride;
    const int ldd      = params.d_stride;

    extern __shared__ int8_t smem[];
    dword4_t* lds_a      = reinterpret_cast<dword4_t*>(smem);
    float*    lds_alpha  = reinterpret_cast<float*>(smem + BlockM * params.k);
    int32_t*  lds_route  = reinterpret_cast<int32_t*>(lds_alpha + BlockM);

    // ------------------------------------------------------------------------
    // 1. Load entire BlockM x K FP8 activation tile + per-row metadata into LDS once.
    //    Pipelined: issue up to 4 A loads in flight, wait once, then write LDS.
    // ------------------------------------------------------------------------
    if (tid < BlockM) {
        const int route = resolve_routed_row(params, sorted_row0 + tid);
        lds_route[tid] = route;
        lds_alpha[tid] = (route >= 0)
            ? (params.scale_a_ptr[route] * params.topk_weights[route])
            : 0.0f;
    }

    buffer_rsrc_t a_rsrc = make_buffer_rsrc<true>(
        params.a_ptr, lda, static_cast<uint32_t>(params.m * lda));
    const int row_chunks_k = steps * 8; // 8 x 16B chunks per 128-K stage
    const int total_chunks = BlockM * row_chunks_k;
    const uint32_t zero_soff = 0;
    for (int slot = tid; slot < total_chunks; slot += kAresThreads) {
        const int row = slot / row_chunks_k;
        const int gc  = slot % row_chunks_k;
        const int st  = gc >> 3;
        const int c   = gc & 7;
        const int route = resolve_routed_row(params, sorted_row0 + row);
        const uint32_t voff = (route >= 0)
            ? static_cast<uint32_t>(route * lda + gc * 16)
            : 0x80000000u;
        dword4_t v;
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0\n\t"
                     "s_waitcnt vmcnt(0)\n\t"
                     : "=&v"(v) : "v"(voff), "s"(a_rsrc), "s"(zero_soff) : "memory");
        lds_a[st * (BlockM * 8) + row * 8 + (c ^ (row & 7))] = v;
    }

    // ------------------------------------------------------------------------
    // 2. Setup Marlin pair32 B descriptor & LDS read base addresses
    // ------------------------------------------------------------------------
    const char* expert_b_ptr = reinterpret_cast<const char*>(params.b_ptr)
                             + static_cast<int64_t>(expert_id) * N * params.k;
    buffer_rsrc_t b_rsrc = make_buffer_rsrc<false>(expert_b_ptr, 0, 0x80000000u);
    b_rsrc[1] += 0x40800000;

    const int n0_rel      = wave_id * kAresWaveN + lane_row * 2;
    const int b_lane_voff = (((n0_rel / 16) * 4 + lane_kg) * 16 + (n0_rel % 16)) * 16;

    const float* expert_sb_ptr = params.scale_b_ptr + static_cast<int64_t>(expert_id) * N;
    const int col_pair_rel = wave_id * kAresWaveN + lane_row * 2;

    const int row_swz = lane_row & 7;
    const uint32_t a_lds_h0_base = static_cast<uint32_t>(
        reinterpret_cast<size_t>(smem) + lane_row * kAresStageK + (lane_kg ^ row_swz) * 16);
    const uint32_t a_lds_h1_base = static_cast<uint32_t>(
        reinterpret_cast<size_t>(smem) + lane_row * kAresStageK + ((lane_kg + 4) ^ row_swz) * 16);

    BFragmentPack b_regs[2];
    auto prefetch_b = [&]<int BufIdx>(int n_blk, int st) {
        const int soff_h0 = st * kAresStageK * N + n_blk * 16384;
        const int soff_h1 = soff_h0 + 64 * N;
        load_b_pair32_tile_to_reg(
            b_rsrc,
            b_regs[BufIdx].raw_b128[0], b_regs[BufIdx].raw_b128[1],
            b_regs[BufIdx].raw_b128[2], b_regs[BufIdx].raw_b128[3],
            b_lane_voff, b_lane_voff + 16,
            soff_h0, soff_h1);
    };

    // Prefetch first B tile(s) while LDS writes & barrier complete
    prefetch_b.template operator()<0>(n_block0, 0);
    if (steps >= 2 && (steps & 1) == 0) {
        prefetch_b.template operator()<1>(n_block0, 1);
    } else if (steps == 1 && n_iters > 1) {
        prefetch_b.template operator()<1>(n_block0 + 1, 0);
    }

    // THE ONLY BARRIER IN THE ENTIRE KERNEL
    wait_vmem<0>();
    wait_lds<0>();
    sync_all_waves();

    buffer_rsrc_t output_rsrc;
    if constexpr (UseBufferStore) {
        output_rsrc = make_buffer_rsrc<false>(params.d_ptr, 0, 0x80000000u);
    }
    OutT* output_ptr = reinterpret_cast<OutT*>(params.d_ptr);

    const int lane_m_grp = lane_id >> 4;
    const int q_group    = (lane_id >> 2) & 3;
    const int g_lane     = lane_id & 3;

    AFragmentPack a_regs[4];

    // ------------------------------------------------------------------------
    // 3. Stream n_iters N-blocks reusing A & metadata in LDS with ZERO barriers
    // ------------------------------------------------------------------------
    auto run_step = [&]<int BufIdx>(int st, fp32x4_t* acc_o) {
        const uint32_t st_off = static_cast<uint32_t>(st * kStageBytes);
        lds_read_a_x4<0>(a_lds_h0_base + st_off, a_regs);
        wait_lds<0>();
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int acc = m * 2;
            acc_o[acc]     = mmac_fp8_16x16x32(b_regs[BufIdx].k_frag[0], a_regs[m].k_frag[0], acc_o[acc]);
            acc_o[acc]     = mmac_fp8_16x16x32(b_regs[BufIdx].k_frag[1], a_regs[m].k_frag[1], acc_o[acc]);
            acc_o[acc + 1] = mmac_fp8_16x16x32(b_regs[BufIdx].k_frag[2], a_regs[m].k_frag[0], acc_o[acc + 1]);
            acc_o[acc + 1] = mmac_fp8_16x16x32(b_regs[BufIdx].k_frag[3], a_regs[m].k_frag[1], acc_o[acc + 1]);
        }
        if constexpr (kSubTilesM == 8) {
            lds_read_a_x4<8192>(a_lds_h0_base + st_off, a_regs);
            wait_lds<0>();
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int acc = (m + 4) * 2;
                acc_o[acc]     = mmac_fp8_16x16x32(b_regs[BufIdx].k_frag[0], a_regs[m].k_frag[0], acc_o[acc]);
                acc_o[acc]     = mmac_fp8_16x16x32(b_regs[BufIdx].k_frag[1], a_regs[m].k_frag[1], acc_o[acc]);
                acc_o[acc + 1] = mmac_fp8_16x16x32(b_regs[BufIdx].k_frag[2], a_regs[m].k_frag[0], acc_o[acc + 1]);
                acc_o[acc + 1] = mmac_fp8_16x16x32(b_regs[BufIdx].k_frag[3], a_regs[m].k_frag[1], acc_o[acc + 1]);
            }
        }

        lds_read_a_x4<0>(a_lds_h1_base + st_off, a_regs);
        wait_lds<0>();
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int acc = m * 2;
            acc_o[acc]     = mmac_fp8_16x16x32(b_regs[BufIdx].k_frag[4], a_regs[m].k_frag[0], acc_o[acc]);
            acc_o[acc]     = mmac_fp8_16x16x32(b_regs[BufIdx].k_frag[5], a_regs[m].k_frag[1], acc_o[acc]);
            acc_o[acc + 1] = mmac_fp8_16x16x32(b_regs[BufIdx].k_frag[6], a_regs[m].k_frag[0], acc_o[acc + 1]);
            acc_o[acc + 1] = mmac_fp8_16x16x32(b_regs[BufIdx].k_frag[7], a_regs[m].k_frag[1], acc_o[acc + 1]);
        }
        if constexpr (kSubTilesM == 8) {
            lds_read_a_x4<8192>(a_lds_h1_base + st_off, a_regs);
            wait_lds<0>();
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int acc = (m + 4) * 2;
                acc_o[acc]     = mmac_fp8_16x16x32(b_regs[BufIdx].k_frag[4], a_regs[m].k_frag[0], acc_o[acc]);
                acc_o[acc]     = mmac_fp8_16x16x32(b_regs[BufIdx].k_frag[5], a_regs[m].k_frag[1], acc_o[acc]);
                acc_o[acc + 1] = mmac_fp8_16x16x32(b_regs[BufIdx].k_frag[6], a_regs[m].k_frag[0], acc_o[acc + 1]);
                acc_o[acc + 1] = mmac_fp8_16x16x32(b_regs[BufIdx].k_frag[7], a_regs[m].k_frag[1], acc_o[acc + 1]);
            }
        }
    };

    auto write_epilogue = [&](int n_blk, const fp32x4_t* acc_o) {
        const int col_base = n_blk * kAresBlockN;
        const fp32x2_t col_scale = *reinterpret_cast<const fp32x2_t*>(
            expert_sb_ptr + col_base + col_pair_rel);
        const int out_col = col_base + wave_id * kAresWaveN + q_group * 8;

#pragma unroll
        for (int m = 0; m < kSubTilesM; ++m) {
            const int acc = m * 2;
            uint32_t packed[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float ra_s = lds_alpha[m * 16 + r * 4 + lane_m_grp];
                const fp32x2_t ra = {ra_s, ra_s};
                fp32x2_t pv = {acc_o[acc][r], acc_o[acc + 1][r]};
                pv = mul_f32x2(pv, ra);
                pv = mul_f32x2(pv, col_scale);
                const u16x2_t out2 = pack_f32x2_to_out<OutT>(pv);
                packed[r] = __builtin_bit_cast(uint32_t, out2);
            }
            const i32x4_t out4 = transpose_4x4_u32(packed[0], packed[1], packed[2], packed[3], lane_id);
            const int32_t dst_row = lds_route[m * 16 + g_lane * 4 + lane_m_grp];
            if (dst_row >= 0) {
                if constexpr (UseBufferStore) {
                    const uint32_t byte_off = static_cast<uint32_t>(
                        (dst_row * ldd + out_col) * static_cast<int>(sizeof(OutT)));
                    asm volatile("buffer_store_dwordx4 %0, %1, %2, 0 offen slc\n"
                                 :: "v"(out4), "v"(byte_off), "s"(output_rsrc)
                                 : "memory");
                } else {
                    i32x4_t* dst = reinterpret_cast<i32x4_t*>(
                        output_ptr + static_cast<int64_t>(dst_row) * ldd + out_col);
                    __builtin_nontemporal_store(out4, dst);
                }
            }
        }
    };

    if (steps == 1) {
        // Single 128-K stage: ping-pong B across N-blocks (n_iters is even >= 2)
#pragma unroll 1
        for (int ni = 0; ni < n_iters; ni += 2) {
            fp32x4_t acc0[kSubTilesM * 2] = {};
            wait_vmem<4>();
            run_step.template operator()<0>(0, acc0);
            if (ni + 2 < n_iters) {
                prefetch_b.template operator()<0>(n_block0 + ni + 2, 0);
            }
            write_epilogue(n_block0 + ni, acc0);

            fp32x4_t acc1[kSubTilesM * 2] = {};
            if (ni + 2 < n_iters) {
                wait_vmem<4>();
            } else {
                wait_vmem<0>();
            }
            run_step.template operator()<1>(0, acc1);
            if (ni + 3 < n_iters) {
                prefetch_b.template operator()<1>(n_block0 + ni + 3, 0);
            }
            write_epilogue(n_block0 + ni + 1, acc1);
        }
    } else if ((steps & 1) == 0) {
        // Even steps >= 2 (e.g. K=256, 512): static buffer indices 0/1 across all ni
#pragma unroll 1
        for (int ni = 0; ni < n_iters; ++ni) {
            const int n_blk = n_block0 + ni;
            fp32x4_t acc_o[kSubTilesM * 2] = {};

#pragma unroll 1
            for (int st = 0; st < steps; st += 2) {
                wait_vmem<4>();
                run_step.template operator()<0>(st, acc_o);
                if (st + 2 < steps) {
                    prefetch_b.template operator()<0>(n_blk, st + 2);
                } else if (ni + 1 < n_iters) {
                    prefetch_b.template operator()<0>(n_blk + 1, 0);
                }

                if (st + 2 < steps || ni + 1 < n_iters) {
                    wait_vmem<4>();
                } else {
                    wait_vmem<0>();
                }
                run_step.template operator()<1>(st + 1, acc_o);
                if (st + 3 < steps) {
                    prefetch_b.template operator()<1>(n_blk, st + 3);
                } else if (ni + 1 < n_iters) {
                    prefetch_b.template operator()<1>(n_blk + 1, 1);
                }
            }
            write_epilogue(n_blk, acc_o);
        }
    } else {
        // Odd steps >= 3 (e.g. K=384): simple single-buffer loop with wait_vmem<0>()
        // to keep register pressure minimal and guarantee deterministic ordering.
#pragma unroll 1
        for (int ni = 0; ni < n_iters; ++ni) {
            const int n_blk = n_block0 + ni;
            fp32x4_t acc_o[kSubTilesM * 2] = {};
            if (ni > 0) {
                prefetch_b.template operator()<0>(n_blk, 0);
                wait_vmem<0>();
            }
#pragma unroll 1
            for (int st = 0; st < steps; ++st) {
                run_step.template operator()<0>(st, acc_o);
                if (st + 1 < steps) {
                    prefetch_b.template operator()<0>(n_blk, st + 1);
                    wait_vmem<0>();
                }
            }
            write_epilogue(n_blk, acc_o);
        }
    }
}

} // namespace moe_c_w8a8_fp8_wasp
