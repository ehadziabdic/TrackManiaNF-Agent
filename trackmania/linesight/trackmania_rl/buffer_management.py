"""
This file's main entry point is the function fill_buffer_from_rollout_with_n_steps_rule().
Its main inputs are a rollout_results object (obtained from a GameInstanceManager object), and a buffer to be filled.
It reassembles the rollout_results object into transitions, as defined in /trackmania_rl/experience_replay/experience_replay_interface.py
"""

import math
import random

import numpy as np
from numba import jit
from torchrl.data import ReplayBuffer

from config_files import config_copy
from trackmania_rl.experience_replay.experience_replay_interface import Experience
from trackmania_rl.reward_shaping import speedslide_quality_tarmac


@jit(nopython=True)
def get_potential(state_float):
    # https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf
    vector_vcp_to_vcp_further_ahead = state_float[65:68] - state_float[62:65]
    vector_vcp_to_vcp_further_ahead_normalized = vector_vcp_to_vcp_further_ahead / np.linalg.norm(vector_vcp_to_vcp_further_ahead)

    return (
        config_copy.shaped_reward_dist_to_cur_vcp
        * max(
            config_copy.shaped_reward_min_dist_to_cur_vcp,
            min(config_copy.shaped_reward_max_dist_to_cur_vcp, np.linalg.norm(state_float[62:65])),
        )
    ) + (config_copy.shaped_reward_point_to_vcp_ahead * (vector_vcp_to_vcp_further_ahead_normalized[2] - 1))


_STEER_LEFT_ACTIONS = (1, 4, 7, 10)
_STEER_RIGHT_ACTIONS = (2, 5, 8, 11)


def steer_dir(action: int) -> int:
    """Return -1 for a left-steering action, +1 for right, 0 for straight."""
    if action in _STEER_LEFT_ACTIONS:
        return -1
    if action in _STEER_RIGHT_ACTIONS:
        return 1
    return 0


def action_for_step(rollout_results: dict, step_index: int):
    """The action that caused the transition into frame step_index.

    reward_into[i] holds the reward of the transition (i-1 -> i), and that
    transition was caused by actions[i-1]. Reading actions[i] instead charged
    action-based terms one frame early and left the last action of a rollout
    untaxed.
    """
    actions = rollout_results.get("actions")
    if actions is None:
        return None
    index = step_index - 1
    if index < 0 or index >= len(actions):
        return None
    action = actions[index]
    if action is None or (isinstance(action, float) and math.isnan(action)):
        return None
    return action


def action_pair_for_step(rollout_results: dict, step_index: int):
    """The two actions that led into frame step_index: (previous, current)."""
    current = action_for_step(rollout_results, step_index)
    previous = action_for_step(rollout_results, step_index - 1)
    return previous, current


def brake_penalty_zone_contains(zone: int) -> bool:
    """True when the brake tax applies at this zone.

    The tax used to have only a lower bound, which meant it charged the
    reference lap for braking into the finish (it brakes 72% of its frames from
    zone 5680 on) and said nothing about the braking in the tunnel, where the
    reference lap brakes 0% and the policy brakes 48.7%.
    """
    lo = int(getattr(config_copy, "engineered_brake_penalty_zone_lo", 5000))
    hi = getattr(config_copy, "engineered_brake_penalty_zone_hi", None)
    if hi is None:
        return zone >= lo
    return lo <= zone <= int(hi)


def steering_flip_zone_contains(zone: int) -> bool:
    """True when the steering flip tax applies at this zone."""
    lo = getattr(config_copy, "engineered_steering_flip_reward_zone_lo", None)
    hi = getattr(config_copy, "engineered_steering_flip_reward_zone_hi", None)
    if lo is None and hi is None:
        return True
    lo = 0 if lo is None else int(lo)
    hi = 10**9 if hi is None else int(hi)
    return lo <= zone <= hi


def lateral_penalty_for_frame(
    rollout_results: dict,
    step_index: int,
    coefficient: float,
    zone_lo: int,
    zone_hi: int,
    deadband_m: float,
) -> float:
    """Graded cost for lateral error in the final sector.

    The final straight used to price lateral error only with a -6 cliff at the
    corridor edge, so a car that sat 10 m off the line paid nothing until it
    hit the wall. This helper prices the excess over a deadband on every frame
    of the configured window, using state_float[62], the x component of the
    vector to the first look-ahead zone center in the car frame (metres).
    """
    if coefficient == 0:
        return 0.0
    zones = rollout_results.get("current_zone_idx")
    states = rollout_results.get("state_float")
    if zones is None or states is None or step_index < 0 or step_index >= len(zones) or step_index >= len(states):
        return 0.0
    zone = int(zones[step_index])
    if zone < int(zone_lo) or zone > int(zone_hi):
        return 0.0
    try:
        lateral = float(states[step_index][62])
    except Exception:
        return 0.0
    if not math.isfinite(lateral):
        return 0.0
    excess = max(0.0, abs(lateral) - float(deadband_m))
    return float(coefficient) * excess


def action_dependent_rewards(
    rollout_results: dict,
    step_index: int,
    brake_penalty: float = 0.0,
    steering_flip_reward: float = 0.0,
) -> float:
    """The rewards of frame step_index that depend on the action.

    The action that caused the transition into frame i is actions[i-1], because
    reward_into[i] is the reward of the transition (i-1 -> i). Reading
    actions[i] instead charged action-based terms one frame early and left the
    last action of a rollout untaxed.
    """
    total = 0.0
    action = action_for_step(rollout_results, step_index)
    if action is None:
        return total
    zone = int(rollout_results["current_zone_idx"][step_index])
    if brake_penalty != 0 and action >= 6 and brake_penalty_zone_contains(zone):
        # Small tax on brake actions in the configured window, to discourage
        # slowing down before the speed sector and the finish.
        total += brake_penalty
    if steering_flip_reward != 0:
        # Tax on alternating steer direction: the reward function otherwise
        # tolerates twitchy left/right spam as long as progress continues.
        previous, current = action_pair_for_step(rollout_results, step_index)
        prev_dir = steer_dir(previous)
        curr_dir = steer_dir(current)
        if prev_dir != 0 and curr_dir != 0 and prev_dir != curr_dir and steering_flip_zone_contains(zone):
            total += steering_flip_reward
    return total


def fill_buffer_from_rollout_with_n_steps_rule(
    buffer: ReplayBuffer,
    buffer_test: ReplayBuffer,
    rollout_results: dict,
    n_steps_max: int,
    gamma: float,
    discard_non_greedy_actions_in_nsteps: bool,
    engineered_speedslide_reward: float,
    engineered_neoslide_reward: float,
    engineered_kamikaze_reward: float,
    engineered_close_to_vcp_reward: float,
    engineered_steering_flip_reward: float = 0.0,
    engineered_boost_stability_reward: float = 0.0,
    engineered_finish_reward: float = 0.0,
    engineered_off_track_penalty: float = 0.0,
    engineered_takeoff_reward: float = 0.0,
    engineered_brake_penalty: float = 0.0,
    engineered_airborne_reward: float = 0.0,
    engineered_grounded_reward: float = 0.0,
    engineered_lateral_penalty: float = 0.0,
):
    assert len(rollout_results["frames"]) == len(rollout_results["current_zone_idx"])
    n_frames = len(rollout_results["frames"])

    number_memories_added_train = 0
    number_memories_added_test = 0
    Experiences_For_Buffer = []
    Experiences_For_Buffer_Test = []
    list_to_fill = Experiences_For_Buffer_Test if random.random() < config_copy.buffer_test_ratio else Experiences_For_Buffer

    gammas = (gamma ** np.linspace(1, n_steps_max, n_steps_max)).astype(
        np.float32
    )  # Discount factor that will be placed in front of next_step in Bellman equation, depending on n_steps chosen

    reward_into = np.zeros(n_frames)
    for i in range(1, n_frames):
        reward_into[i] += config_copy.constant_reward_per_ms * (
            config_copy.ms_per_action
            if (i < n_frames - 1 or ("race_time" not in rollout_results))
            else rollout_results["race_time"] - (n_frames - 2) * config_copy.ms_per_action
        )
        reward_into[i] += (
            rollout_results["meters_advanced_along_centerline"][i] - rollout_results["meters_advanced_along_centerline"][i - 1]
        ) * config_copy.reward_per_m_advanced_along_centerline
        if engineered_finish_reward != 0 and "race_time" in rollout_results and i == n_frames - 1:
            # Terminal bonus for actually crossing the finish line.
            reward_into[i] += engineered_finish_reward
        if engineered_off_track_penalty != 0 and rollout_results.get("off_track") and i == n_frames - 1:
            # Terminal penalty for terminating outside the road corridor.
            reward_into[i] += engineered_off_track_penalty
        if engineered_takeoff_reward != 0 and "takeoff_idx" in rollout_results and i == rollout_results.get("takeoff_idx") + 1:
            # One-time takeoff bonus/penalty at the frame AFTER the last grounded one.
            reward_into[i] += engineered_takeoff_reward * float(rollout_results["takeoff_bonus"])
        reward_into[i] += action_dependent_rewards(
            rollout_results,
            i,
            brake_penalty=engineered_brake_penalty,
            steering_flip_reward=engineered_steering_flip_reward,
        )
        if engineered_lateral_penalty != 0 and i < n_frames - 1:
            reward_into[i] += lateral_penalty_for_frame(
                rollout_results,
                i,
                engineered_lateral_penalty,
                int(config_copy.engineered_lateral_penalty_zone_lo),
                int(config_copy.engineered_lateral_penalty_zone_hi),
                float(config_copy.engineered_lateral_penalty_deadband_m),
            )
        zone_i = int(rollout_results["current_zone_idx"][i])
        # Wheels contact, aligned with frames (nan on the synthetic finish frame).
        try:
            wheels = rollout_results["car_gear_and_wheels"][i]
        except Exception:
            wheels = None
        grounded_count = None
        if wheels is not None:
            try:
                grounded_count = float(np.sum(np.asarray(wheels, dtype=np.float32)[4:8] > 0.5))
            except Exception:
                grounded_count = None
        # Air reward for the whole race EXCEPT the tunnel (covered high
        # plateau, zones 4450-5050) and the parts after it, PLUS a dedicated
        # fly window (zones 5050-5450) where flying is the fast line.
        zone_lo_brake = getattr(config_copy, "engineered_airborne_fly_lo", 5050)
        zone_hi_brake = getattr(config_copy, "engineered_airborne_fly_hi", 5450)
        air_ok = (
            zone_i < getattr(config_copy, "engineered_airborne_tunnel_lo", 4450)
            or zone_lo_brake <= zone_i <= zone_hi_brake
        )
        if (
            engineered_airborne_reward != 0
            and zone_i >= getattr(config_copy, "engineered_airborne_zone_lo", 0)
            and air_ok
        ):
            if grounded_count == 0.0:
                reward_into[i] += engineered_airborne_reward
        # Grounded bonus once the car is back down (fly section ends ~zone
        # 5450), but only when actually moving fast (not creeping/braking).
        if (
            engineered_grounded_reward != 0
            and zone_i >= getattr(config_copy, "engineered_grounded_zone_lo", 5450)
            and grounded_count is not None
            and grounded_count >= 1.0
        ):
            forward_speed = None
            try:
                forward_speed = float(rollout_results["state_float"][i][58])
            except Exception:
                forward_speed = None
            min_speed = getattr(config_copy, "engineered_grounded_min_forward_speed_m_per_s", 40.0)
            if forward_speed is None or forward_speed >= min_speed:
                reward_into[i] += engineered_grounded_reward
        if i < n_frames - 1:
            if config_copy.final_speed_reward_per_m_per_s != 0 and rollout_results["state_float"][i][58] > 0:
                # car has velocity *forward*
                reward_into[i] += config_copy.final_speed_reward_per_m_per_s * (
                    np.linalg.norm(rollout_results["state_float"][i][56:59]) - np.linalg.norm(rollout_results["state_float"][i - 1][56:59])
                )
            if engineered_speedslide_reward != 0 and np.all(rollout_results["state_float"][i][25:29]):
                # all wheels touch the ground
                reward_into[i] += engineered_speedslide_reward * max(
                    0.0,
                    1 - abs(speedslide_quality_tarmac(rollout_results["state_float"][i][56], rollout_results["state_float"][i][58]) - 1),
                )  # TODO : indices 25:29, 56 and 58 are hardcoded, this is bad....

            # lateral speed is higher than 2 meters per second
            reward_into[i] += (
                engineered_neoslide_reward if abs(rollout_results["state_float"][i][56]) >= 2.0 else 0
            )  # TODO : 56 is hardcoded, this is bad....
            # kamikaze reward
            if (
                engineered_kamikaze_reward != 0
                and rollout_results["actions"][i] <= 2
                or np.sum(rollout_results["state_float"][i][25:29]) <= 1
            ):
                reward_into[i] += engineered_kamikaze_reward
            if engineered_close_to_vcp_reward != 0:
                reward_into[i] += engineered_close_to_vcp_reward * max(
                    config_copy.engineered_reward_min_dist_to_cur_vcp,
                    min(config_copy.engineered_reward_max_dist_to_cur_vcp, np.linalg.norm(rollout_results["state_float"][i][62:65])),
                )
            if engineered_boost_stability_reward != 0:
                # Explicit bonus for being planted (all four wheels down, small
                # lateral speed, small yaw rate) while inside the seeded boost
                # span. Outside the span this is inert.
                boost_range = getattr(config_copy, "boost_seed_zone_range", None)
                if boost_range is not None:
                    zone = int(rollout_results["current_zone_idx"][i])
                    if boost_range[0] <= zone <= boost_range[1]:
                        sf = rollout_results["state_float"][i]
                        grounded = bool(np.all(sf[25:29]) > 0.5)
                        lat = abs(float(sf[56]))
                        yaw = abs(float(sf[54]))
                        if grounded and lat <= 2.0 and yaw <= 1.0:
                            reward_into[i] += engineered_boost_stability_reward
    for i in range(n_frames - 1):  # Loop over all frames that were generated
        # Switch memory buffer sometimes
        if random.random() < 0.1:
            list_to_fill = Experiences_For_Buffer_Test if random.random() < config_copy.buffer_test_ratio else Experiences_For_Buffer

        n_steps = min(n_steps_max, n_frames - 1 - i)
        if discard_non_greedy_actions_in_nsteps:
            try:
                first_non_greedy = rollout_results["action_was_greedy"][i + 1 : i + n_steps].index(False) + 1
                n_steps = min(n_steps, first_non_greedy)
            except ValueError:
                pass

        rewards = np.empty(n_steps_max).astype(np.float32)
        for j in range(n_steps):
            rewards[j] = (gamma**j) * reward_into[i + j + 1] + (rewards[j - 1] if j >= 1 else 0)

        state_img = rollout_results["frames"][i]
        state_float = rollout_results["state_float"][i]
        state_potential = get_potential(rollout_results["state_float"][i])

        # Get action that was played
        action = rollout_results["actions"][i]
        assisted_flags = rollout_results.get("action_was_assisted")
        if assisted_flags is not None and i < len(assisted_flags) and assisted_flags[i]:
            # The anti-stall assist substituted this action. It is not the
            # policy's choice, so training on it would teach the policy to
            # drive on actions it never picked. The state itself is still
            # useful, and the n-step chain of the surrounding frames is
            # unaffected.
            continue
        terminal_actions = float((n_frames - 1) - i) if "race_time" in rollout_results else math.inf
        next_state_has_passed_finish = ((i + n_steps) == (n_frames - 1)) and ("race_time" in rollout_results)

        if not next_state_has_passed_finish:
            next_state_img = rollout_results["frames"][i + n_steps]
            next_state_float = rollout_results["state_float"][i + n_steps]
            next_state_potential = get_potential(rollout_results["state_float"][i + n_steps])
        else:
            # It doesn't matter what next_state_img and next_state_float contain, as the transition will be forced to be final
            next_state_img = state_img
            next_state_float = state_float
            next_state_potential = 0

        list_to_fill.append(
            Experience(
                state_img,
                state_float,
                state_potential,
                action,
                n_steps,
                rewards,
                next_state_img,
                next_state_float,
                next_state_potential,
                gammas,
                terminal_actions,
            )
        )
    number_memories_added_train += len(Experiences_For_Buffer)
    if len(Experiences_For_Buffer) > 1:
        buffer.extend(Experiences_For_Buffer)
    elif len(Experiences_For_Buffer) == 1:
        buffer.add(Experiences_For_Buffer[0])
    number_memories_added_test += len(Experiences_For_Buffer_Test)
    if len(Experiences_For_Buffer_Test) > 1:
        buffer_test.extend(Experiences_For_Buffer_Test)
    elif len(Experiences_For_Buffer_Test) == 1:
        buffer_test.add(Experiences_For_Buffer_Test[0])

    return buffer, buffer_test, number_memories_added_train, number_memories_added_test
