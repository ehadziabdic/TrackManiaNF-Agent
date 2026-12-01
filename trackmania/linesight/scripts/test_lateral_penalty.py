"""Plain-assert tests for the final-sector graded lateral penalty.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\test_lateral_penalty.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config_files import config_v5_finetune as config
from trackmania_rl.buffer_management import lateral_penalty_for_frame

ZONE = 5700


def rollout(lateral_m, zone=ZONE, n=4):
    state = np.zeros(70, dtype=np.float32)
    state[62] = float(lateral_m)
    states = [state.copy() for _ in range(n)]
    return {"current_zone_idx": [zone] * n, "state_float": states, "actions": [0] * n}


def test_zero_inside_deadband():
    r = rollout(3.5)
    assert lateral_penalty_for_frame(r, 1, -0.002, 5450, 5872, 4.0) == 0.0


def test_linear_beyond_deadband_and_signed_by_coefficient():
    r = rollout(8.0)
    assert abs(lateral_penalty_for_frame(r, 1, -0.002, 5450, 5872, 4.0) + 0.008) < 1e-9
    assert abs(lateral_penalty_for_frame(r, 1, 0.002, 5450, 5872, 4.0) - 0.008) < 1e-9


def test_abs_value_punishes_both_sides():
    left = lateral_penalty_for_frame(rollout(-8.0), 1, -0.002, 5450, 5872, 4.0)
    right = lateral_penalty_for_frame(rollout(8.0), 1, -0.002, 5450, 5872, 4.0)
    assert left == right < 0


def test_inert_outside_window_and_with_zero_coefficient():
    assert lateral_penalty_for_frame(rollout(8.0, zone=5449), 1, -0.002, 5450, 5872, 4.0) == 0.0
    assert lateral_penalty_for_frame(rollout(8.0, zone=5873), 1, -0.002, 5450, 5872, 4.0) == 0.0
    assert lateral_penalty_for_frame(rollout(8.0), 1, 0.0, 5450, 5872, 4.0) == 0.0


def test_missing_or_nonfinite_features_are_zero():
    r = rollout(8.0)
    r["state_float"][1][62] = np.nan
    assert lateral_penalty_for_frame(r, 1, -0.002, 5450, 5872, 4.0) == 0.0


def test_total_for_a_persistent_offset_is_bounded():
    penalty = lateral_penalty_for_frame(rollout(8.0), 1, -0.002, 5450, 5872, 4.0)
    assert abs(penalty * 211 + 1.688) < 1e-6
    assert penalty * 211 > -6.0  # less than the off-track cliff


def test_deadband_8_prices_less_than_4_at_the_stall_zone():
    # Helper-level check only: the coefficient in the live config is now 0.0,
    # but the helper must remain well-behaved if a future experiment enables it.
    r = rollout(11.0, zone=5820)
    pen_db8 = lateral_penalty_for_frame(r, 1, -0.005, 5450, 5872, 8.0)
    pen_db4 = lateral_penalty_for_frame(r, 1, -0.005, 5450, 5872, 4.0)
    assert 0 > pen_db8 > pen_db4


def test_config_pins_lateral_penalty_and_preserves_brake_tax():
    # 2026-11-26 audit: the -0.005 per-frame penalty accumulated to 21.17 and
    # 27.85 on the recorded final-sector rollouts versus a +3.0 finish bonus.
    # Reverted to 0; the brake tax is unchanged from the healthy recipe.
    assert config.engineered_lateral_penalty_schedule == [(0, 0.0)]
    assert (config.engineered_lateral_penalty_zone_lo, config.engineered_lateral_penalty_zone_hi) == (5450, 5872)
    assert config.engineered_lateral_penalty_deadband_m == 8.0
    assert config.engineered_brake_penalty_schedule == [(0, -0.05)]
    assert (config.engineered_brake_penalty_zone_lo, config.engineered_brake_penalty_zone_hi) == (5050, 5450)
    assert config.run_name == "a13_iqn_v5"


if __name__ == "__main__":
    failures = 0
    tests = [name for name in globals() if name.startswith("test_") and callable(globals()[name])]
    for name in sorted(tests):
        try:
            globals()[name]()
            print(f"PASS {name}")
        except Exception as exc:
            failures += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failures} passed, {failures} failed")
    sys.exit(1 if failures else 0)
