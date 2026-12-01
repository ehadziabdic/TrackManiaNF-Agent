"""Plain-assert regression test for the v5 gather crash, no game and no pytest.

On 2026-11-12 at 21:59:52 the v5 learner crashed with
"RuntimeError: gather(): Expected dtype int64 for index". The first-action
perturbation stores a plain Python int as the action of the first transition
of every rollout, while np.argmax stores numpy.int64. fast_collate_cpu chose
the batch dtype from the first sampled transition, so a perturbed transition
landing first made the whole batch int32.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\test_action_dtype.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trackmania_rl.buffer_utilities import fast_collate_cpu


class ExperienceLike:
    """Only the action attribute is needed by fast_collate_cpu."""

    def __init__(self, action):
        self.action = action


def test_a_python_int_action_collates_to_int64():
    batch = [ExperienceLike(3), ExperienceLike(np.int64(4))]
    collated = fast_collate_cpu(batch, "action")
    assert collated.dtype == np.int64, f"got {collated.dtype}"
    assert collated.tolist() == [3, 4]


def test_a_numpy_int_action_still_collates_to_int64():
    batch = [ExperienceLike(np.int64(4)), ExperienceLike(np.int64(5))]
    collated = fast_collate_cpu(batch, "action")
    assert collated.dtype == np.int64, f"got {collated.dtype}"


def test_the_result_is_a_valid_gather_index():
    # The exact operation that crashed: gather on a (n, n_actions) tensor.
    batch = [ExperienceLike(2), ExperienceLike(np.int64(0))]
    actions = torch.as_tensor(fast_collate_cpu(batch, "action")).unsqueeze(-1)
    q_values = torch.arange(24, dtype=torch.float32).reshape(2, 12)
    gathered = q_values.gather(1, actions)
    assert gathered.shape == (2, 1)
    assert gathered.flatten().tolist() == [2.0, 12.0]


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
