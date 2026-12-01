"""Plain-assert tests for the first-action perturbation, no game and no pytest.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\test_first_action_perturbation.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trackmania_rl.policy_wrappers import make_first_action_perturber


class FixedRng:
    """A random.Random stand-in that always answers the same way."""

    def __init__(self, value, action):
        self.value = value
        self.action = action

    def random(self):
        return self.value

    def randrange(self, n):
        assert 0 <= self.action < n, f"action {self.action} outside [0, {n})"
        return self.action


class StubPolicy:
    """Returns the same answer every call and counts the calls."""

    def __init__(self, action=5, value=1.25):
        self.action = action
        self.value = value
        self.calls = 0
        self.q_values = np.arange(12, dtype=np.float32)

    def __call__(self, img_inputs_uint8, float_inputs):
        self.calls += 1
        return self.action, True, self.value, self.q_values


IMG = np.zeros((1, 4, 4), dtype=np.uint8)
FLOATS = np.zeros(8, dtype=np.float32)


def test_probability_zero_never_changes_the_first_action():
    policy = StubPolicy(action=5)
    wrapped = make_first_action_perturber(policy, 0.0, 12, rng=FixedRng(0.0, 7))
    action, greedy, value, q_values = wrapped(IMG, FLOATS)
    assert action == 5
    assert greedy is True
    assert value == 1.25


def test_probability_one_always_perturbs_the_first_action():
    policy = StubPolicy(action=5)
    wrapped = make_first_action_perturber(policy, 1.0, 12, rng=FixedRng(0.999, 7))
    action, greedy, value, q_values = wrapped(IMG, FLOATS)
    assert action == 7
    assert greedy is False
    # The value and the q values still describe the state, not the random pick.
    assert value == 1.25
    assert q_values.shape == (12,)


def test_only_the_first_call_is_perturbed():
    policy = StubPolicy(action=5)
    wrapped = make_first_action_perturber(policy, 1.0, 12, rng=FixedRng(0.0, 7))
    first = wrapped(IMG, FLOATS)
    second = wrapped(IMG, FLOATS)
    third = wrapped(IMG, FLOATS)
    assert first[0] == 7 and first[1] is False
    assert second[0] == 5 and second[1] is True
    assert third[0] == 5 and third[1] is True
    assert policy.calls == 3


def test_a_new_wrapper_is_armed_again():
    # One wrapper per rollout: the next attempt gets its own perturbation.
    policy = StubPolicy(action=5)
    first_rollout = make_first_action_perturber(policy, 1.0, 12, rng=FixedRng(0.0, 7))
    second_rollout = make_first_action_perturber(policy, 1.0, 12, rng=FixedRng(0.0, 9))
    assert first_rollout(IMG, FLOATS)[0] == 7
    assert second_rollout(IMG, FLOATS)[0] == 9


def test_the_roll_of_the_dice_decides():
    policy = StubPolicy(action=5)
    # random() below the probability perturbs, above it does not.
    below = make_first_action_perturber(policy, 0.25, 12, rng=FixedRng(0.10, 7))
    above = make_first_action_perturber(policy, 0.25, 12, rng=FixedRng(0.30, 7))
    assert below(IMG, FLOATS)[0] == 7
    assert above(IMG, FLOATS)[0] == 5


def test_guards_reject_impossible_settings():
    policy = StubPolicy()
    for probability in (-0.1, 1.1):
        try:
            make_first_action_perturber(policy, probability, 12)
        except ValueError:
            pass
        else:
            raise AssertionError(f"probability {probability} was accepted")
    try:
        make_first_action_perturber(policy, 0.5, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("n_actions 0 was accepted")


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
