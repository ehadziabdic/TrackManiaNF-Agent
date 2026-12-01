"""Plain-assert tests for the brake duty telemetry.

Why this exists: both collapses of 2026-11-11 and 2026-11-12 started with the
learner removing the braking in the descent. The brake duty in zones 5050-5450
fell from about 38 percent to 15 percent and then to 6.5 percent before the
finish rate fell. It is the earliest observable sign of the chain, so it is
worth one number per rollout.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\test_brake_duty.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trackmania_rl.utilities import brake_duty_in_zone_window

FLY_LO = 5050
FLY_HI = 5450


def test_brake_actions_are_the_six_to_eleven():
    from trackmania_rl.utilities import BRAKE_ACTION_INDICES

    assert BRAKE_ACTION_INDICES == frozenset({6, 7, 8, 9, 10, 11})


def test_duty_is_the_share_of_braking_frames_inside_the_window():
    # 10 frames in the window, 4 of them braking.
    actions = [0, 6, 0, 0, 7, 0, 0, 0, 8, 0]
    zones = [5100] * 10
    duty = brake_duty_in_zone_window(actions, zones, FLY_LO, FLY_HI)
    assert abs(duty - 0.3) < 1e-9, duty


def test_frames_outside_the_window_are_ignored():
    actions = [6, 6, 6, 6, 0, 0]
    zones = [5000, 5000, 6000, 6000, 5200, 5200]
    duty = brake_duty_in_zone_window(actions, zones, FLY_LO, FLY_HI)
    assert duty == 0.0, duty


def test_the_window_bounds_are_inclusive():
    actions = [6, 0, 0]
    zones = [FLY_LO, FLY_HI, FLY_HI + 1]
    duty = brake_duty_in_zone_window(actions, zones, FLY_LO, FLY_HI)
    assert abs(duty - 0.5) < 1e-9, duty


def test_a_rollout_that_never_enters_the_window_gives_zero():
    assert brake_duty_in_zone_window([6, 6], [100, 200], FLY_LO, FLY_HI) == 0.0


def test_an_empty_rollout_gives_zero():
    assert brake_duty_in_zone_window([], [], FLY_LO, FLY_HI) == 0.0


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
