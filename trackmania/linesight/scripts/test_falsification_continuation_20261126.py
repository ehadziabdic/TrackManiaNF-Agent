"""Pre-flight gate for the 2026-11-26 endstall falsification continuation.

Run:  python scripts/test_falsification_continuation_20261126.py

This run continues the PRESERVED endstall snapshot (frame ~9.92M) past 10.5M
with identical config, off the deliverable. These tests fail (red) until the
live save dir is staged from that snapshot, and pass (green) once staged.
The known-good 19 Nov deliverable backup must remain intact throughout.
"""

import hashlib
import json
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "save" / "a13_iqn_v5"
FAILED = ROOT / "save" / "a13_iqn_v5_backup_20261126_1800_REVIEW_endstall"
GOOD = ROOT / "save" / "a13_iqn_v5_backup_20261119_finalseed"
BASELINE = ROOT / "train_mode" / "falsification_baseline_20261126.json"
CONFIGS = [
    ROOT / "config_files" / "config.py",
    ROOT / "config_files" / "config_copy.py",
    ROOT / "config_files" / "config_v5_finetune.py",
]
FILES = [
    "weights1.torch", "weights2.torch", "optimizer1.torch", "scaler.torch",
    "accumulated_stats.joblib", "curriculum_0.pkl", "curriculum_1.pkl",
]
HEALTHY_HASH = "05E4C65B8FAA360EA816465D4F0F095423C843ED339FDFFDB77FD89FFCB5C0CB"


def _sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _frames(path):
    return int(joblib.load(path / "accumulated_stats.joblib").get("cumul_number_frames_played", 0))


def test_configs_still_byte_identical_and_healthy():
    hashes = [_sha(p) for p in CONFIGS]
    assert len(set(hashes)) == 1, f"configs diverged: {hashes}"
    assert hashes[0] == HEALTHY_HASH, f"config hash drifted: {hashes[0]}"


def test_deliverable_backup_still_intact():
    missing = [f for f in FILES if not (GOOD / f).exists()]
    assert not missing, f"known-good backup missing: {missing}"
    assert _frames(GOOD) == 7_507_046, "known-good backup frame count changed"


def test_endstall_snapshot_intact():
    missing = [f for f in FILES if not (FAILED / f).exists()]
    assert not missing, f"endstall snapshot missing: {missing}"
    f = _frames(FAILED)
    assert 9_900_000 <= f <= 10_000_000, f"unexpected endstall frame count: {f}"


def test_live_save_matches_current_authorized_state():
    # The continuation ran from 18:38 until the pre-registered gate failed at
    # 19:02. While TRAINING, live must descend from the endstall snapshot;
    # once back in REVIEW it must be byte-identical to the 19 Nov known-good
    # checkpoint again. Both invariants are checked so the test stays valid
    # after the experiment closes.
    for name in FILES:
        assert (LIVE / name).exists(), f"live save missing {name}"
    state = json.loads((ROOT / "train_mode" / "state.json").read_text(encoding="utf-8"))
    if state.get("mode") == "REVIEW":
        for name in FILES:
            assert _sha(LIVE / name) == _sha(GOOD / name), f"live {name} not restored to known-good"
        assert _frames(LIVE) == 7_507_046, "live frame count is not the restored known-good"
    else:
        assert _frames(LIVE) >= _frames(FAILED), "live save is not descended from the endstall snapshot"


def test_baseline_marker_recorded():
    assert BASELINE.exists(), "TB baseline marker missing"
    b = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert b.get("wall_time") and b.get("frames"), f"incomplete baseline: {b}"


if __name__ == "__main__":
    tests = [n for n in globals() if n.startswith("test_") and callable(globals()[n])]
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
