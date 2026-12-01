"""Plain-assert tests for what counts as an all-time best lap.

Why this exists: a cutoff reports the cutoff duration as its race time, so a
rollout that ran into the 120 second wall was saved as if it were a 120 second
lap. It went into the alltime_min_ms counter and into the best_runs folder
(the from-scratch run of 2026-11-12 saved its first "best lap" as
A13_120_000). Only a rollout that actually crossed the line may set the
record.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\test_best_lap.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trackmania_rl.utilities import is_new_alltime_best


def _finished(race_time_ms):
    return {"race_finished": True, "race_time": race_time_ms}


def _cutoff(race_time_ms=120_000):
    return {"race_finished": False, "race_time": race_time_ms}


def test_a_finished_lap_beats_the_record():
    assert is_new_alltime_best({"started_from_line": True}, _finished(32_000), {"A13": 32_330}, "A13") is True


def test_a_lap_that_only_ties_the_record_is_not_a_new_record():
    assert is_new_alltime_best({"started_from_line": True}, _finished(32_330), {"A13": 32_330}, "A13") is False


def test_a_finished_lap_that_is_slower_does_not():
    assert is_new_alltime_best({"started_from_line": True}, _finished(33_000), {"A13": 32_330}, "A13") is False


def test_a_cutoff_is_never_a_best_lap():
    # This is the case that saved A13_120_000.
    assert is_new_alltime_best({"started_from_line": True}, _cutoff(120_000), {}, "A13") is False


def test_a_cutoff_does_not_beat_an_empty_record():
    assert is_new_alltime_best({"started_from_line": True}, _cutoff(120_000), {"A13": 99999999999}, "A13") is False


def test_a_lap_from_a_curriculum_state_is_not_a_record():
    # A lap that starts mid-track is not comparable with a lap time.
    assert is_new_alltime_best({"started_from_line": False}, _finished(20_000), {}, "A13") is False


def test_a_rollout_without_the_flag_counts_as_a_line_start():
    assert is_new_alltime_best({}, _finished(40_000), {}, "A13") is True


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
