"""Plain-assert tests for the ghost-to-.inputs converter.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\test_alt_ghost_inputs.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_alt_ghost_inputs as builder


class Event:
    def __init__(self, time, event_name, enabled):
        self.time = time
        self.event_name = event_name
        self.enabled = enabled


def test_intervals_are_paired_in_event_order():
    events = [
        Event(0, "Accelerate", True),
        Event(100, "SteerLeft", True),
        Event(250, "SteerLeft", False),
        Event(300, "Accelerate", False),
        Event(400, "Brake", True),
        Event(900, "Brake", False),
    ]
    intervals = builder.control_intervals(events, 1000)
    assert intervals["Accelerate"] == [(0, 300)]
    assert intervals["SteerLeft"] == [(100, 250)]
    assert intervals["Brake"] == [(400, 900)]


def test_unclosed_final_interval_endsat_the_recording_boundary():
    events = [Event(10, "Accelerate", True)]
    intervals = builder.control_intervals(events, 500)
    assert intervals["Accelerate"] == [(10, 500)]


def test_fake_and_horn_controls_are_ignored():
    events = [
        Event(0, "_FakeIsRaceRunning", True),
        Event(10, "Horn", True),
        Event(50, "Accelerate", True),
        Event(200, "Accelerate", False),
        Event(200, "_FakeFinishLine", True),
        Event(200, "Horn", False),
    ]
    intervals = builder.control_intervals(events, 500)
    assert intervals["Accelerate"] == [(50, 200)]
    assert intervals["SteerLeft"] == []


def test_invalid_pairs_are_rejected():
    for events in (
        [Event(10, "Accelerate", False)],
        [Event(10, "Accelerate", True), Event(20, "Accelerate", True)],
        [Event(10, "Accelerate", True), Event(9999, "Accelerate", False)],
    ):
        try:
            builder.control_intervals(events, 500)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid control track was accepted")


def test_lines_are_sorted_and_use_telemetry_names():
    intervals = {
        "Accelerate": [(0, 1000)],
        "Brake": [(500, 700)],
        "SteerLeft": [(100, 150)],
        "SteerRight": [],
    }
    assert builder.build_lines(intervals) == [
        "0.00-1.00 press up",
        "0.10-0.15 press left",
        "0.50-0.70 press down",
    ]


def test_overlapping_actions_are_reported():
    intervals = {
        "Accelerate": [(0, 1000)],
        "Brake": [(500, 700)],
        "SteerLeft": [(0, 200)],
        "SteerRight": [(100, 300)],
    }
    overlaps = builder.overlapping_actions(intervals)
    assert ("Accelerate", "SteerLeft", 0, 200) in overlaps
    assert ("SteerLeft", "SteerRight", 100, 200) in overlaps


def test_builder_parses_the_real_ghost(tmp_path=None):
    ghost = ROOT / "ghosts" / "A13-Race_ALT_Wirtual_28.080.Replay.Gbx"
    entries, duration, names = builder.load_control_track(ghost)
    assert duration == 28080
    assert set(names) >= {"Accelerate", "Brake", "SteerLeft", "SteerRight"}
    intervals = builder.control_intervals(entries, duration)
    assert intervals["Accelerate"]
    assert sum(len(spans) for spans in intervals.values()) >= 40
    assert builder.build_lines(intervals)


if __name__ == "__main__":
    failures = 0
    tests = [name for name in globals() if name.startswith("test_") and callable(globals()[name])]
    for name in sorted(tests):
        try:
            tests_name = name
            globals()[name]()
            print(f"PASS {name}")
        except Exception as exc:
            failures += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failures} passed, {failures} failed")
    sys.exit(1 if failures else 0)
