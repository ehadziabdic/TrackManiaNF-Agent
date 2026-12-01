"""Plain-assert tests for the price of an unsuccessful rollout.

Why this exists: the reward charges a per frame time cost of
constant_reward_per_ms and pays a distance reward per metre, and the finish
bonus was 3.0. A lap of 40 s over 2930 m therefore nets

    0.01 * 2930 - 0.0012 * 40000 + 3.0 = -16.2

while a rollout that ended early through the no-VCP watchdog, which carries
no terminal penalty at all, nets

    0.01 * 2717 - 0.0012 * 33950 = -13.5

so ending the rollout was worth 2.7 more than finishing it, and a rollout
that stalled at zone 280 was worth -3.5, which is 12.7 better than a clean
lap. That is what the collapse did: the policy learned to die early. The
learning rate only changed how fast it got there.

The fix is to make an unsuccessful rollout cost at least as much as the time
it is given before the watchdog fires. These tests pin that invariant.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\test_failure_cost.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config_files import config_copy

# The reference lap of this map: 2930 m of line, a 32.33 s lap, and the
# policy now laps in 39 to 41 s.
LAP_DISTANCE_M = 2930.0
LAP_TIME_MS = 40_000.0
FINISH_BONUS = 3.0


def finishing_lap_reward():
    return (
        config_copy.reward_per_m_advanced_along_centerline * LAP_DISTANCE_M
        + config_copy.constant_reward_per_ms * LAP_TIME_MS
        + config_copy.engineered_finish_reward_schedule[0][1]
    )


def worst_unsuccessful_rollout_reward():
    """The most profitable way to fail: die at once, with no distance and no penalty.

    The no-VCP watchdog ends the rollout after its timeout, so the cheapest
    failure is a rollout that never moves: it pays the whole timeout and
    nothing else.
    """
    timeout_ms = config_copy.cutoff_rollout_if_no_vcp_passed_within_duration_ms
    return config_copy.constant_reward_per_ms * timeout_ms


def test_dying_at_once_is_worth_less_than_finishing():
    assert worst_unsuccessful_rollout_reward() < finishing_lap_reward(), (
        worst_unsuccessful_rollout_reward(),
        finishing_lap_reward(),
    )


def test_the_no_vcp_watchdog_waits_long_enough_to_price_the_failure():
    # The timeout has to be long enough that the cheapest possible failure,
    # dying at once with no distance and no penalty, is worth less than
    # finishing the lap.
    needed_ms = finishing_lap_reward() / (-config_copy.constant_reward_per_ms)
    assert config_copy.cutoff_rollout_if_no_vcp_passed_within_duration_ms > needed_ms, (
        config_copy.cutoff_rollout_if_no_vcp_passed_within_duration_ms,
        needed_ms,
    )


def test_the_final_zone_relaxation_is_longer_than_the_global_watchdog():
    # The relaxation exists so that a car that stumbles near the gate still
    # gets its chance to finish. It must not become a tighter cutoff.
    assert config_copy.final_zone_no_vcp_cutoff_ms > config_copy.cutoff_rollout_if_no_vcp_passed_within_duration_ms, (
        config_copy.final_zone_no_vcp_cutoff_ms,
        config_copy.cutoff_rollout_if_no_vcp_passed_within_duration_ms,
    )


def test_a_rollout_that_dies_in_the_descent_is_worth_less_than_finishing():
    # The measured failure of 2026-11-12: the car flew the descent, landed
    # off the road and died at zone 5453 after 33.9 s. The no-VCP watchdog
    # carries no penalty, so the price of that failure is the time it is
    # given before the watchdog fires.
    death_distance_m = (5453 - 19) * 0.5
    death_time_ms = 33_950.0 + config_copy.cutoff_rollout_if_no_vcp_passed_within_duration_ms
    reward = (
        config_copy.reward_per_m_advanced_along_centerline * death_distance_m
        + config_copy.constant_reward_per_ms * death_time_ms
    )
    assert reward < finishing_lap_reward(), (reward, finishing_lap_reward())


def test_a_rollout_that_stalls_at_zone_280_is_worth_less_than_finishing():
    # The measured failure of 2026-11-11: the car stalled at zone 280 after
    # about 4 s, with no penalty because the no-VCP watchdog carries none.
    stall_distance_m = (280 - 19) * 0.5
    stall_time_ms = 4_000.0 + config_copy.cutoff_rollout_if_no_vcp_passed_within_duration_ms
    reward = (
        config_copy.reward_per_m_advanced_along_centerline * stall_distance_m
        + config_copy.constant_reward_per_ms * stall_time_ms
    )
    assert reward < finishing_lap_reward(), (reward, finishing_lap_reward())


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
