"""Launch assist: stop the policy from reversing or stalling off the start line.

TMNF reverses when brake is held while the car is stationary.  Actions 6, 7 and
8 hold brake only, and actions 9, 10 and 11 hold brake and accelerate together,
where brake wins at standstill.  A freshly rewound car therefore rolls backwards
if the policy picks any of those actions, and the 2 s no-progress cutoff then
kills the rollout.  This helper keeps the policy's steering choice but forces
accelerate and drops brake while the car is slow, for the first actions of a
rollout.

The function is deliberately free of any game dependency so it can be tested
without launching TrackMania.
"""

from __future__ import annotations


# Actions 0, 1 and 2 are accelerate straight, accelerate left and accelerate
# right, so ``action_idx % 3`` maps all twelve actions onto the accelerate
# action with the same steering.
_FORWARD_ACTIONS = 3


def assisted_action(
    action_idx: int,
    forward_speed: float,
    actions_since_spawn: int,
    enabled: bool = True,
    max_actions: int = 40,
    min_forward_speed: float = 2.0,
) -> int:
    """Return the action that should be sent to the game.

    While the car is slow and the assist window is open, the policy action is
    replaced by its accelerate equivalent: steering is preserved, brake is
    dropped.  Once the car moves forward, or once the window is over, the policy
    action is returned unchanged.
    """
    if not enabled:
        return action_idx
    if actions_since_spawn >= max_actions:
        return action_idx
    if forward_speed >= min_forward_speed:
        return action_idx
    return action_idx % _FORWARD_ACTIONS
