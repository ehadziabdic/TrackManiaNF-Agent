"""Regression test: stable LR for the v5 resume from the 33.9 s checkpoint (2026-11-27).

Why this exists:
  Resume A (19 Nov checkpoint, LR 1e-6..4.72e-6) was stable and produced the
  33.92 s lap. Resume B (33.92 checkpoint, same config, LR 4.99e-6..1e-5)
  degraded: explo finish 0.318 -> 0.195, final stalls 0.108 -> 0.386,
  action gap 0.173 -> 0.088, IQN quantile spread and TD falling while loss
  fell (overfitting signature). The safe ceiling is bracketed between
  4.72e-6 (stable) and ~7.5e-6 (degraded), so the resume config must keep
  LR at or below 5e-6 for the whole segment.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\test_v5_stable_lr.py
"""

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from trackmania_rl.utilities import from_exponential_schedule

FROZEN_HASH = "05E4C65B8FAA360EA816465D4F0F095423C843ED339FDFFDB77FD89FFCB5C0CB"
CEILING = 5e-6
FRAMES = (9_000_000, 9_650_000, 10_000_000, 11_000_000, 11_500_000, 13_000_000, 15_500_000)


def _load_stable():
    try:
        from config_files import config_v5_stable as cfg
    except ImportError as exc:
        raise AssertionError(f"config_v5_stable.py missing: {exc}")
    return cfg


def test_lr_cap_across_resume_window():
    cfg = _load_stable()
    for frame in FRAMES:
        lr = from_exponential_schedule(cfg.lr_schedule, frame)
        assert lr <= CEILING, f"LR at {frame} is {lr:.3g} > {CEILING:.3g}"


def test_run_name_unchanged():
    cfg = _load_stable()
    assert cfg.run_name == "a13_iqn_v5", f"run_name is {cfg.run_name!r}"


def test_frozen_deliverables_untouched():
    for name in ("config.py", "config_copy.py", "config_v5_finetune.py"):
        path = ROOT / "config_files" / name
        digest = hashlib.sha256(path.read_bytes()).hexdigest().upper()
        assert digest == FROZEN_HASH, f"{name} hash {digest} != {FROZEN_HASH}"


def _source_without_lr_schedule(path):
    """Return source lines with the lr_schedule assignment and its comments removed."""
    lines = []
    skipping = False
    for raw in path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if stripped.startswith("lr_schedule = ["):
            skipping = True
            continue
        if skipping:
            if stripped == "]":
                skipping = False
            continue
        if stripped.startswith("#") or not stripped:
            continue
        lines.append(stripped)
    return lines


def test_only_lr_schedule_differs_from_deliverable():
    base = ROOT / "config_files" / "config.py"
    stable = ROOT / "config_files" / "config_v5_stable.py"
    a, b = _source_without_lr_schedule(base), _source_without_lr_schedule(stable)
    assert a == b, "config_v5_stable.py differs from config.py outside lr_schedule"


if __name__ == "__main__":
    tests = [
        test_lr_cap_across_resume_window,
        test_run_name_unchanged,
        test_frozen_deliverables_untouched,
        test_only_lr_schedule_differs_from_deliverable,
    ]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {t.__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
