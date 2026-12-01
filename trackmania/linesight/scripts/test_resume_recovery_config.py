"""Regression test: healthy LR schedule restored (2026-11-26).

Why this exists:
  The 2026-11-20 "recovery" change replaced the v2/19-Nov LR schedule with
  1e-6 at 9.6M, 3e-6 at 10.5M and 5e-6 at 12M. At 8M frames the healthy recipe
  used 5e-5 while the live recipe used ~2.6e-6, a 19x cut. The value net could
  not refit after the lateral-penalty reward change and the finish rate fell
  from 58-63% to 23%. The healthy schedule is restored from
  `save/a13_iqn_v5/best_runs/A13_34_240/config.bak.py` (19 Nov).

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\test_resume_recovery_config.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config_files import config_copy as cfg
from trackmania_rl.utilities import from_exponential_schedule


def test_healthy_lr_at_8m_and_10m():
    lr_8m = from_exponential_schedule(cfg.lr_schedule, 8_000_000)
    assert lr_8m >= 1e-5, f"LR at 8M is {lr_8m:.3g}, expected >= 1e-5 (19 Nov healthy recipe)"
    lr_10m = from_exponential_schedule(cfg.lr_schedule, 10_000_000)
    assert abs(lr_10m - 5e-5) < 1e-9, f"LR at 10M is {lr_10m:.3g}, expected 5e-5"


def test_lr_never_collapses_between_3m_and_12m():
    for frame in (4_000_000, 6_000_000, 8_000_000, 10_000_000, 11_500_000):
        lr = from_exponential_schedule(cfg.lr_schedule, frame)
        assert lr >= 1e-5, f"LR at {frame} is {lr:.3g}, expected >= 1e-5"


def test_policy_head_freeze_disabled():
    value = int(getattr(cfg, "policy_head_freeze_batches", 0))
    assert value == 0, f"policy_head_freeze_batches is {value}, expected 0 (19 Nov healthy recipe)"


if __name__ == "__main__":
    tests = [test_healthy_lr_at_8m_and_10m, test_lr_never_collapses_between_3m_and_12m, test_policy_head_freeze_disabled]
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
