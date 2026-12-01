"""Plain-assert tests for the action attribution in the reward pipeline.

The bug this guards against: reward_into[i] holds the reward of the transition
(i-1 -> i), which was caused by actions[i-1], but the brake tax used to read
actions[i]. That charged the tax one frame early and left the last action of
every rollout untaxed.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\test_reward_attribution.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trackmania_rl.buffer_management import (
    action_dependent_rewards,
    action_for_step,
    action_pair_for_step,
    brake_penalty_zone_contains,
    steer_dir,
)


def _rollout(actions, zones=None):
    n = len(actions)
    if zones is None:
        # Inside the live brake tax window (5050 to 5450).
        zones = [5200] * n
    return {"actions": list(actions), "current_zone_idx": list(zones)}


def test_action_for_step_uses_the_previous_action():
    rollout = _rollout([0, 10, 2, 3])
    # The transition into frame 2 was caused by actions[1].
    assert action_for_step(rollout, 2) == 10
    assert action_for_step(rollout, 3) == 2


def test_action_for_step_has_no_value_outside_the_rollout():
    rollout = _rollout([0, 10])
    # There is no transition into frame 0, and frame 99 is far past the end.
    assert action_for_step(rollout, 0) is None
    assert action_for_step(rollout, 99) is None


def test_action_for_step_ignores_the_nan_finish_frame():
    rollout = _rollout([0, 10, float("nan")])
    assert action_for_step(rollout, 3) is None


def test_action_pair_for_step_returns_previous_and_current():
    rollout = _rollout([1, 2, 0])
    # The pair that led into frame 2 is (actions[0], actions[1]).
    previous, current = action_pair_for_step(rollout, 2)
    assert previous == 1
    assert current == 2


def test_brake_tax_is_charged_on_the_transition_the_brake_caused():
    # The brake is action 10 at index 1, so it caused the transition into
    # frame 2 and must be charged there, not on frame 1.
    rollout = _rollout([0, 10, 0, 0])
    assert action_dependent_rewards(rollout, 1, brake_penalty=-0.05) == 0.0
    assert action_dependent_rewards(rollout, 2, brake_penalty=-0.05) == -0.05
    assert action_dependent_rewards(rollout, 3, brake_penalty=-0.05) == 0.0


def test_the_last_action_of_a_rollout_is_taxed():
    # actions[-1] is the synthetic finish frame (nan), so the last real action
    # is actions[-2] and it must be charged on the terminal frame.
    rollout = _rollout([0, 0, 10, float("nan")])
    assert action_dependent_rewards(rollout, 3, brake_penalty=-0.05) == -0.05


def test_steering_flip_tax_fires_on_alternating_steering():
    # left then right, then left then right again.
    rollout = _rollout([1, 2, 1, 2])
    assert action_dependent_rewards(rollout, 2, steering_flip_reward=-0.02) == -0.02
    assert action_dependent_rewards(rollout, 3, steering_flip_reward=-0.02) == -0.02


def test_steering_flip_tax_ignores_sustained_steering():
    rollout = _rollout([1, 1, 1, 1])
    assert action_dependent_rewards(rollout, 2, steering_flip_reward=-0.02) == 0.0


def test_steer_dir():
    assert steer_dir(0) == 0
    assert steer_dir(1) == -1
    assert steer_dir(2) == 1
    assert steer_dir(7) == -1
    assert steer_dir(8) == 1
    assert steer_dir(11) == 1


def test_brake_zone_window_respects_both_bounds():
    # The live window is the fly window 5050-5450 (Phase B1): the reference
    # lap brakes 0.0 percent of its frames there and holds 116.8 m/s, while
    # the policy brakes 34.7 percent in the tube and 38.3 percent in the
    # descent. The old window started at 5680, where the reference lap brakes
    # 72 percent of its frames on its way into the finish.
    assert brake_penalty_zone_contains(5050)
    assert brake_penalty_zone_contains(5450)
    assert not brake_penalty_zone_contains(5049)
    assert not brake_penalty_zone_contains(5451)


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
