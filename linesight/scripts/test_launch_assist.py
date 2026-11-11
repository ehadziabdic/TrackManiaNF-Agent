"""Plain-assert tests for the launch assist, no game and no pytest needed.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\test_launch_assist.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trackmania_rl.tmi_interaction.launch_assist import assisted_action


def test_brake_actions_become_accelerate():
    assert assisted_action(6, 0.0, 0) == 0
    assert assisted_action(7, 0.0, 0) == 1
    assert assisted_action(8, 0.0, 0) == 2


def test_brake_and_accelerate_actions_become_accelerate():
    # At standstill brake wins over accelerate, so these reverse as well.
    assert assisted_action(9, 0.0, 0) == 0
    assert assisted_action(10, 0.0, 0) == 1
    assert assisted_action(11, 0.0, 0) == 2


def test_steering_is_preserved():
    assert assisted_action(0, 0.0, 0) == 0
    assert assisted_action(1, 0.0, 0) == 1
    assert assisted_action(2, 0.0, 0) == 2
    assert assisted_action(3, 0.0, 0) == 0
    assert assisted_action(4, 0.0, 0) == 1
    assert assisted_action(5, 0.0, 0) == 2


def test_moving_car_is_not_assisted():
    assert assisted_action(7, 5.0, 0) == 7
    assert assisted_action(7, 2.0, 0) == 7


def test_assist_window_expires():
    assert assisted_action(7, 0.0, 39) == 1
    assert assisted_action(7, 0.0, 40) == 7
    assert assisted_action(7, 0.0, 100) == 7


def test_disabled_never_changes_the_action():
    assert assisted_action(7, 0.0, 0, enabled=False) == 7


def test_whole_rollout_window_is_an_anti_stall():
    # launch_assist_max_actions is raised to cover the whole rollout, which
    # turns the helper into a general anti-stall: slow states anywhere get
    # throttle with the policy steering kept, so a greedy policy cannot
    # deadlock itself by holding a steer-only action until the car stops.
    window = 1_000_000
    assert assisted_action(5, 0.0, 5000, max_actions=window) == 2
    assert assisted_action(5, 1.9, 5000, max_actions=window) == 2
    assert assisted_action(5, 2.0, 5000, max_actions=window) == 5
    assert assisted_action(8, 0.0, 5000, max_actions=window) == 2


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
