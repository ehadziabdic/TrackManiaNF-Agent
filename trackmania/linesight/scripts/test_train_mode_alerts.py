"""Tests for the autonomous record alerts and dual-target comparison.

Run:  python scripts/test_train_mode_alerts.py
"""

import importlib.util
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("tm_check", ROOT / "scripts" / "train_mode_check.py")
tm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tm)


def test_reference_constants():
    assert tm.V2_BEST_S == 32.330
    assert tm.GHOST_BEST_S == 31.430
    assert tm.GHOST_BEST_S < tm.V2_BEST_S
    assert tm.ALERT_SCRIPT.exists()


def test_eta_hours_from_improving_envelope():
    now = time.time()
    laps = [(now - 7200, 34.5), (now - 3600, 34.0), (now, 33.5)]
    eta = tm._eta_hours(33.5, 32.330, laps)
    assert eta is not None and abs(eta - 2.34) < 0.05, eta


def test_eta_none_when_not_improving():
    now = time.time()
    laps = [(now - 7200, 34.0), (now - 3600, 34.0), (now, 34.0)]
    assert tm._eta_hours(34.0, 32.330, laps) is None
    assert tm._eta_hours(32.0, 32.330, laps) is None


def test_alert_targets_are_one_shot_and_ghost_first():
    m = {"best_lap_ms": 31.4}  # beats both the ghost and v2
    targets = tm._alert_targets({}, m)
    assert [t[0] for t in targets] == ["alerted_ghost", "alerted_v2"]
    assert [t[0] for t in tm._alert_targets({"alerted_v2": "t"}, m)] == ["alerted_ghost"]
    assert tm._alert_targets({"alerted_ghost": "t", "alerted_v2": "t"}, m) == []
    assert [t[0] for t in tm._alert_targets({}, {"best_lap_ms": 32.0})] == ["alerted_v2"]
    assert tm._alert_targets({}, {"best_lap_ms": 33.0}) == []


def test_record_text_contains_both_number_and_label():
    text = tm._record_text("your 31.430 s PB ghost", 31.400, 31.430)
    assert "31.400 s" in text and "31.430 s" in text and "PB ghost" in text
    assert "0.030 s" in text


def test_dedupe_guard_and_force():
    last = datetime.now(timezone.utc).isoformat()
    state = {"last_check": last}
    now = datetime.now(timezone.utc).timestamp()
    skip, age = tm._should_skip(state, now, False)
    assert skip and age < 1
    assert tm._should_skip(state, now, True)[0] is False
    assert tm._should_skip({}, now, False)[0] is False
    old = datetime.fromtimestamp(now - 7200, timezone.utc).isoformat()
    assert tm._should_skip({"last_check": old}, now, False)[0] is False


if __name__ == "__main__":
    tests = [name for name in globals() if name.startswith("test_") and callable(globals()[name])]
    failed = 0
    for name in sorted(tests):
        try:
            globals()[name]()
            print(f"PASS {name}")
        except Exception as exc:
            failed += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
