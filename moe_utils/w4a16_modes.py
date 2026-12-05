# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Simplified W4A16 mode catalog shared by runtime and tuning.

Mirrors the static mode tables in csrc_for_aiter/936_938/moe_w4a16_config.h:
  - family=0 (decode) : generalized K, BM in {16, 32}, sorting=1 (moe_align)
  - family=1 (prefill): StreamHalfK, BM in {64, 128}, BN=256, sorting=1 (moe_align)
  - family=3 (wasp)   : 12-wave WASP, BM in {64, 128, 256}, BN=256, sorting in {0 (CK), 1 (moe_align)}

Legacy decode (moe_w4a16_opt.h) and K-specialized kernels (g2_bstat, Resident-A,
ReduceK dispatch) are excluded from mode selection and tuning.
"""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

from .channel_mode import mode


W4A16_MODE_SCHEMA = "w4a16"
W4A16_CSV_NAME = "tuned_moe_c_w4a16_group.csv"
W4A16_CSV_QUANT = "int4_w4a16_group"
W4A16_GROUP_SIZE = 32
DECODE_BK = 128


@dataclass(frozen=True)
class ModeSpec:
    stage: int
    sorting: int
    family: int
    bm: int
    profile: int
    implementation: str  # "decode" | "prefill" | "wasp"
    template: Dict[str, int]
    unfused_profile: Optional[int] = None


def mode_specs() -> List[ModeSpec]:
    """Declare active W4A16 modes matching moe_w4a16_config.h."""
    modes: List[ModeSpec] = []

    # Family 0: Generalized Decode (sorting = 1 moe_align)
    decode_cfgs = (
        (1, 16, 64, 101),
        (1, 32, 128, 102),
        (2, 16, 128, 101),
        (2, 16, 256, 102),
        (2, 32, 128, 101),
        (2, 32, 256, 102),
    )
    for stage, bm, bn, prof in decode_cfgs:
        kw = 2 if bn == 64 else 1
        params = dict(bm=bm, bn=bn, bk=DECODE_BK, kw=kw, silu=False)
        modes.append(ModeSpec(stage, 1, 0, bm, prof, "decode", params))
        if stage == 1:
            modes.append(ModeSpec(stage, 1, 0, bm, prof + 100, "decode", dict(params, silu=True), prof))

    # Family 1: General Prefill StreamHalfK (sorting = 1 moe_align, BN = 256)
    for stage in (1, 2):
        for bm in (64, 128):
            params = dict(bm=bm, bn=256, bk=128, silu=False)
            modes.append(ModeSpec(stage, 1, 1, bm, 101, "prefill", params))
            if stage == 1:
                modes.append(ModeSpec(stage, 1, 1, bm, 201, "prefill", dict(params, silu=True), 101))

    # Family 3: Prefill WASP (sorting = 0 CK & sorting = 1 moe_align, BN = 256, WavesM = 1)
    for stage in (1, 2):
        for sorting in (0, 1):
            for bm in (64, 128, 256):
                params = dict(bm=bm, bn=256, bk=64, waves_m=1, silu=False)
                modes.append(ModeSpec(stage, sorting, 3, bm, 101, "wasp", params))
                if stage == 1:
                    modes.append(ModeSpec(stage, sorting, 3, bm, 201, "wasp", dict(params, silu=True), 101))

    return modes


W4A16_SPECS: Dict[int, ModeSpec] = {
    mode(s.stage, s.sorting, s.family, s.bm, s.profile): s for s in mode_specs()
}
W4A16_MODES_BY_STAGE: Dict[int, Tuple[int, ...]] = {
    stage: tuple(value for value, spec in W4A16_SPECS.items() if spec.stage == stage)
    for stage in (1, 2)
}


def w4a16_spec(mode_id: int) -> ModeSpec:
    try:
        return W4A16_SPECS[int(mode_id)]
    except KeyError:
        raise ValueError(f"Unknown {W4A16_MODE_SCHEMA} mode: {mode_id}") from None


def w4a16_unfused_mode(mode_id: int) -> Optional[int]:
    spec = w4a16_spec(mode_id)
    if spec.unfused_profile is None:
        return None
    return mode(spec.stage, spec.sorting, spec.family, spec.bm, spec.unfused_profile)


def prune_w4a16_candidates_for_m(modes: Iterable[int], m: int) -> List[int]:
    """Heuristic M-band pruning for fast tuning without losing global optima.

    - m <= 32      : Decode (family=0)
    - 32 < m <= 256: Decode (family=0) + BM=64 Prefill/WASP (family in {1, 3})
    - m > 256      : Prefill StreamHalfK + WASP (family in {1, 3})
    """
    result = []
    for mid in modes:
        spec = w4a16_spec(mid)
        if m <= 32:
            if spec.family == 0:
                result.append(mid)
        elif m <= 256:
            if spec.family == 0 or spec.bm == 64:
                result.append(mid)
        else:
            if spec.family in (1, 3):
                result.append(mid)
    return result
