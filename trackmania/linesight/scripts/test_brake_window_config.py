"""Plain-assert tests that the live Phase B1 brake tax is what the code reads.

The window bounds are covered in test_reward_attribution.py, but nothing pinned
the *config values* themselves. The tax window is read from config_copy at
call time (buffer_management.brake_penalty_zone_contains) and the tax amount
is read from the schedule in the learner, so a wrong or missing value in the
config changes the reward silently and no test fails.

These tests fail if the live tax stops being the Phase B1 fly window
(5050 to 5450, minus 0.05 per brake action) or if config.py and
config_copy.py disagree, which would change the tax on the next restart.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\test_brake_window_config.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config_files import config, config_copy
from trackmania_rl.buffer_management import brake_penalty_zone_contains
from trackmania_rl.utilities import from_linear_schedule

EXPECTED_LO = 5050
EXPECTED_HI = 5450
EXPECTED_PENALTY = -0.05


def test_live_window_is_the_fly_window():
    assert config_copy.engineered_brake_penalty_zone_lo == EXPECTED_LO, config_copy.engineered_brake_penalty_zone_lo
    assert config_copy.engineered_brake_penalty_zone_hi == EXPECTED_HI, config_copy.engineered_brake_penalty_zone_hi


def test_live_penalty_amount_is_minus_zero_point_zero_five():
    value = from_linear_schedule(config_copy.engineered_brake_penalty_schedule, 0)
    assert abs(value - EXPECTED_PENALTY) < 1e-9, value


def test_window_helper_follows_the_live_config():
    assert brake_penalty_zone_contains(EXPECTED_LO)
    assert brake_penalty_zone_contains(EXPECTED_HI)
    assert not brake_penalty_zone_contains(EXPECTED_LO - 1)
    assert not brake_penalty_zone_contains(EXPECTED_HI + 1)
    # The old window (lower bound only, at 5680) charged the reference lap for
    # braking into the finish. That zone must stay out of the window.
    assert not brake_penalty_zone_contains(5680)


def test_master_and_live_config_agree():
    # config_copy.py is regenerated from config.py at every restart, so a
    # difference here means the tax changes the next time training starts.
    for key in (
        "engineered_brake_penalty_schedule",
        "engineered_brake_penalty_zone_lo",
        "engineered_brake_penalty_zone_hi",
    ):
        assert getattr(config, key) == getattr(config_copy, key), key


if __name__ == "__main__":
    failures = 0
    tests = [name for name in globals() if name.startswith("test_") and callable(globals()[name])]
    for name in sorted(tests):
        try:
            globals()[name]()
            print(f"PASS {name}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL {name}: {exc}")
    print(f"\n{len(tests) - failures} passed, {failures} failed")
    sys.exit(1 if failures else 0)
