"""Environment contract checks for the shipped OfflineMania Windows player.

One process, one episode, no_graphics, time_scale=20 (~12s wall clock as
measured 2026-11-12). Asserts the wrapper contract documented in the plan:

* reset() returns a 33-float state and a dict info
* one step() returns a scalar reward, terminated=False, truncated=False
* current_timestep advances by exactly one per step() call
* truncated becomes True exactly at step 2000 (and terminated stays False)

Exit code 0 = contract holds, 1 = violated, 2 = player failed to start.
"""

from __future__ import annotations

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (REPO_ROOT, os.path.join(REPO_ROOT, "Game")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

GAME_FILE = os.path.join(REPO_ROOT, "Game", "Windows", "OfflineMania.exe")

failures: list[str] = []


def check(cond: bool, label: str) -> bool:
    ok = bool(cond)
    print(f"  {'PASS' if ok else 'FAIL'}  {label}")
    if not ok:
        failures.append(label)
    return ok


def main() -> int:
    import numpy as np
    import gymnasium as gym

    import OfflineMania  # noqa: F401  registers 'OfflineMania-v0'

    print(f"game file: {GAME_FILE}")
    env = gym.make("OfflineMania-v0", game_files=GAME_FILE, no_graphics=True, time_scale=20)
    try:
        state, info = env.reset()
        check(isinstance(info, dict), "reset() returns a dict info")
        check(np.asarray(state).shape == (33,), f"reset() state has shape (33,) (got {np.asarray(state).shape})")
        check(np.asarray(state).dtype.kind == "f", f"reset() state is float (got {np.asarray(state).dtype})")

        unwrapped = env.unwrapped
        t0 = getattr(unwrapped, "current_timestep", None)
        check(t0 == 0, f"current_timestep is 0 after reset (got {t0})")

        action = env.action_space.sample()
        check(np.asarray(action).shape == (2,), f"action_space.sample() has shape (2,) (got {np.asarray(action).shape})")
        check(np.all(np.asarray(action) >= -1.0) and np.all(np.asarray(action) <= 1.0), "action_space.sample() inside [-1, 1]")

        state, reward, terminated, truncated, info = env.step(action)
        check(np.asarray(state).shape == (33,), f"step() state has shape (33,) (got {np.asarray(state).shape})")
        check(np.isscalar(reward) or np.asarray(reward).size == 1, f"step() reward is scalar (got {type(reward)})")
        check(isinstance(reward, (int, float, np.number)), f"step() reward is a real number (got {type(reward)})")
        check(bool(terminated) is False, "step() terminated is False")
        check(bool(truncated) is False, "step() truncated is False (episode is not over at step 1)")
        t1 = getattr(unwrapped, "current_timestep", None)
        check(t1 == (t0 or 0) + 1, f"current_timestep advanced by 1 (got {t0} -> {t1})")

        truncated_at = None
        for step in range(2, 2001):
            state, reward, terminated, truncated, info = env.step(env.action_space.sample())
            if bool(truncated):
                truncated_at = step
                break
            if bool(terminated):
                failures.append(f"terminated became True at step {step}; expected truncated at 2000")
                break
        check(truncated_at == 2000, f"truncated becomes True exactly at step 2000 (got {truncated_at})")
    finally:
        env.close()

    print()
    if failures:
        print(f"RESULT: FAIL ({len(failures)} check(s) failed)")
        return 1
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
