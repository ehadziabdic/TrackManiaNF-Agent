"""Wrappers around the exploration policy that shape a single rollout.

The first one exists because TrackMania is deterministic. A greedy policy that
has found one successful input sequence will play exactly that sequence again
on the next attempt from the same state, so it can never discover that a small
change at the start leads somewhere better. The Linesight author hit this on
A12 and solved it by perturbing the first action of every attempt: the agent
still exploits its own policy, but no two attempts are identical.

Evidence: "2,351,672 Attempts to Beat One World Record", 06:03 to 06:43,
docs/references/A12_video_notes.md.

The wrapper perturbs exactly one action per rollout, the first one. The
perturbed action is reported as non-greedy. The n-step truncation rule stops a
chain when a later action is non-greedy, so the states after the perturbed
first action are still collected, and the first transition itself is stored
with the perturbed action. That is the point: the policy sees where a small
change at the start leads without replaying the same inputs forever.
"""

from __future__ import annotations

import random
from typing import Callable, Optional, Tuple

import numpy as np
import numpy.typing as npt

# (image, floats) -> (action index, was greedy, value, q values)
ExplorationPolicy = Callable[
    [npt.NDArray[np.uint8], npt.NDArray[np.float32]],
    Tuple[int, bool, float, npt.NDArray[np.float32]],
]


def make_first_action_perturber(
    policy: ExplorationPolicy,
    probability: float,
    n_actions: int,
    rng: Optional[random.Random] = None,
) -> ExplorationPolicy:
    """Wrap a policy so that its first action of the rollout may be random.

    Args:
        policy: the policy to wrap, normally Inferer.get_exploration_action.
        probability: chance that the first action is replaced by a uniformly
            random one, in [0, 1]. 1.0 perturbs every attempt, which is what
            the A12 experiment did. 0.0 returns the policy untouched.
        n_actions: size of the action space.
        rng: source of randomness, for tests. Defaults to the random module.

    Returns:
        A policy with the same signature. Only its first call is affected; a
        new wrapper has to be created for every rollout.
    """
    if n_actions < 1:
        raise ValueError(f"n_actions must be at least 1, got {n_actions}")
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"probability must be in [0, 1], got {probability}")

    if rng is None:
        rng = random

    armed = True

    def wrapped(
        img_inputs_uint8: npt.NDArray[np.uint8],
        float_inputs: npt.NDArray[np.float32],
    ) -> Tuple[int, bool, float, npt.NDArray[np.float32]]:
        nonlocal armed
        action_idx, is_greedy, value, q_values = policy(img_inputs_uint8, float_inputs)
        if armed:
            armed = False
            # random() returns [0, 1), so 1.0 needs the explicit branch to
            # mean "always".
            if probability >= 1.0 or rng.random() < probability:
                action_idx = int(rng.randrange(n_actions))
                is_greedy = False
        return action_idx, is_greedy, value, q_values

    return wrapped
