# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Shared HIPC mode encoding: stage, sorting, family, BM / 16, profile."""


def mode(stage: int, sorting: int, family: int, bm: int, profile: int) -> int:
    if stage not in (1, 2) or sorting not in (0, 1) or not 0 <= family < 10:
        raise ValueError("invalid mode prefix")
    if bm <= 0 or bm % 16 or bm // 16 >= 100:
        raise ValueError(f"BM is not representable: {bm}")
    if not 0 < profile < 1000:
        raise ValueError(f"profile is not representable: {profile}")
    return stage * 10_000_000 + sorting * 1_000_000 + family * 100_000 + (bm // 16) * 1_000 + profile


def mode_bm(mode_id: int) -> int:
    return mode_id // 1000 % 100 * 16


def supports_fp8_mixed_bm(sorting: int, num_experts: int) -> bool:
    """Mixed BM needs the single-pass sgl_moe_align_block_size_dual kernel."""
    return sorting == 1 and 0 < num_experts <= 1024


def decode_config_pair(sol_id: str, quant: str, num_experts: int):
    parts = sol_id.split("+")
    assert len(parts) == 2, f"Invalid moe_c sol_id: {sol_id}"
    up, down = (int(part) for part in parts)
    assert up // 10000000 == 1 and down // 10000000 == 2, sol_id
    sorting = up // 1000000 % 10
    assert sorting == down // 1000000 % 10, f"moe_c routing mismatch: {sol_id}"
    bm1, bm2 = mode_bm(up), mode_bm(down)
    assert bm1 > 0 and bm2 > 0, f"Invalid moe_c BM: {sol_id}"
    if bm1 != bm2 and quant != "int4_w4a16":
        if quant == "fp8_w8a8":
            if not supports_fp8_mixed_bm(sorting, num_experts):
                raise ValueError(f"FP8 mixed BM requires moe_align and 1 <= E <= 1024: E={num_experts}, {sol_id}")
        else:
            raise AssertionError(f"moe_c BM mismatch: {sol_id}")
    return up, down
