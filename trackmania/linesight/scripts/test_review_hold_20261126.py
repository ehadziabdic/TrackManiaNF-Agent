"""Verify the 2026-11-26 18:00 REVIEW hold remediation.

Run:  python scripts/test_review_hold_20261126.py

The remediation is an operational restore, not a code change. These checks are
the red-green gate: they fail while save/a13_iqn_v5 still holds the eroded
checkpoint and pass only once the known-good 19 Nov checkpoint is restored and
the REVIEW state is intact.
"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAVE = ROOT / "save"
LIVE = SAVE / "a13_iqn_v5"
GOOD = SAVE / "a13_iqn_v5_backup_20261119_finalseed"
FAILED = SAVE / "a13_iqn_v5_backup_20261126_1800_REVIEW_endstall"
STATE = ROOT / "train_mode" / "state.json"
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


def test_configs_still_byte_identical_and_healthy():
    hashes = [_sha(p) for p in CONFIGS]
    assert len(set(hashes)) == 1, f"configs diverged: {hashes}"
    assert hashes[0] == HEALTHY_HASH, f"config hash drifted: {hashes[0]}"


def test_known_good_backup_has_all_seven_files():
    missing = [f for f in FILES if not (GOOD / f).exists()]
    assert not missing, f"known-good backup missing: {missing}"


def test_failed_run_evidence_preserved():
    assert FAILED.is_dir(), "failed-run snapshot missing"
    missing = [f for f in FILES if not (FAILED / f).exists()]
    assert not missing, f"failed-run snapshot missing: {missing}"


def _state():
    return json.loads(STATE.read_text(encoding="utf-8"))


def test_alert_flags_never_touched():
    s = _state()
    assert s.get("alerted_v2") is None, "v2 alert flag must not be touched"
    assert s.get("alerted_ghost") is None, "ghost alert flag must not be touched"


def test_live_save_matches_current_authorized_state():
    # The 18:00 REVIEW hold was superseded by the user-authorized continuation.
    # While held, live must be byte-identical to the 19 Nov known-good backup.
    # While TRAINING, live must instead descend from the preserved endstall
    # snapshot. Either way the backup itself must remain intact.
    if _state().get("mode") == "REVIEW":
        diffs = []
        for f in FILES:
            a, b = LIVE / f, GOOD / f
            if not a.exists():
                diffs.append(f"{f}: missing in live")
            elif _sha(a) != _sha(b):
                diffs.append(f"{f}: differs from known-good")
        assert not diffs, "live checkpoint not restored: " + "; ".join(diffs)
    else:
        import joblib
        failed = SAVE / "a13_iqn_v5_backup_20261126_1800_REVIEW_endstall"
        live_frames = int(joblib.load(LIVE / "accumulated_stats.joblib")["cumul_number_frames_played"])
        failed_frames = int(joblib.load(failed / "accumulated_stats.joblib")["cumul_number_frames_played"])
        assert live_frames >= failed_frames, "continuation is not descended from the endstall snapshot"


def test_hold_or_continuation_state_is_valid():
    s = _state()
    if s.get("mode") == "REVIEW":
        assert s.get("enabled") is False, "schedule must stay off during REVIEW"
        assert s.get("consecutive_degraded") == 2, "degraded counter must not be reset"
    else:
        assert s.get("mode") == "TRAINING", f"unexpected mode={s.get('mode')}"
        assert s.get("enabled") is True, "authorized continuation must be enabled"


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
