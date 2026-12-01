"""Regression test: restored 19 Nov healthy v5 reward (2026-11-26).

The 2026-11-25 change added a per-frame lateral penalty and a misimplemented
"speed reward" to a value net that had already collapsed once from a value
target shock. Both are reverted to the values in the last healthy checkpoint
(`save/a13_iqn_v5/best_runs/A13_34_240/config.bak.py`, 19 Nov, 34.240 s).

The lateral penalty was measured at 21.17 and 27.85 on the two recorded
final-sector trajectories versus a +3.0 finish bonus. It is per-frame, not
per-metre, so a slow finish was worth less than dying. It must stay off until
a potential-based replacement is validated in isolation.

Run:  python scripts/test_speed_final_sector.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config_files import config_copy as cfg
from trackmania_rl.buffer_management import lateral_penalty_for_frame


def test_speed_term_reverted():
    assert cfg.final_speed_reward_as_if_duration_s == 0, (
        f"final_speed_reward_as_if_duration_s = {cfg.final_speed_reward_as_if_duration_s}, expected 0 "
        "(the 0.01*(|v_i|-|v_i-1|) implementation telescopes to a boundary term and cannot price speed)"
    )
    assert cfg.final_speed_reward_per_m_per_s == 0, (
        f"final_speed_reward_per_m_per_s = {cfg.final_speed_reward_per_m_per_s}, expected 0"
    )


def test_lateral_penalty_off():
    coeffs = [v for _, v in cfg.engineered_lateral_penalty_schedule]
    assert all(v == 0.0 for v in coeffs), (
        f"lateral penalty schedule {cfg.engineered_lateral_penalty_schedule} must be inert; "
        "the live -0.005 per frame accumulated to 21-28 versus a +3.0 finish bonus"
    )
    assert cfg.engineered_lateral_penalty_deadband_m == 8.0, (
        f"engineered_lateral_penalty_deadband_m = {cfg.engineered_lateral_penalty_deadband_m}, "
        "expected 8.0 (19 Nov healthy recipe)"
    )


def test_no_lateral_penalty_is_paid_in_final_sector():
    coeff = [v for _, v in cfg.engineered_lateral_penalty_schedule][-1]
    fake = {
        "current_zone_idx": [5800, 5810],
        "state_float": [[0.0] * 62 + [12.0, 0.0, 0.0], [0.0] * 62 + [12.0, 0.0, 0.0]],
    }
    assert lateral_penalty_for_frame(fake, 0, coeff, 5450, 5872, 8.0) == 0.0


if __name__ == "__main__":
    tests = [test_speed_term_reverted, test_lateral_penalty_off, test_no_lateral_penalty_is_paid_in_final_sector]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {t.__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
