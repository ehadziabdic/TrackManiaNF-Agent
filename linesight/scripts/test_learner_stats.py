"""Plain-assert tests for the learner race-stat writes, no game and no pytest needed.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\test_learner_stats.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trackmania_rl.multiprocess.learner_process import _q_value_starting_frame_stats


def test_missing_key_is_skipped():
    # An off-track spawn can end the rollout before the first action is
    # computed, so end_race_stats has no starting-frame q-values. The learner
    # crashed on this exact case at 2026-11-11 14:33.
    assert _q_value_starting_frame_stats({}) == {}


def test_present_key_is_copied():
    assert _q_value_starting_frame_stats({"q_value_0_starting_frame": 1.25}) == {
        "q_value_0_starting_frame": 1.25
    }


def test_other_keys_are_ignored():
    stats = _q_value_starting_frame_stats(
        {"q_value_0_starting_frame": 1.25, "value_starting_frame": 0.5}
    )
    assert stats == {"q_value_0_starting_frame": 1.25}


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
