"""Regression test: replay-reuse fix for v5 resume (2026-11-27).

Why this exists:
  Every resume from a good v5 checkpoint eroded even with LR pinned at 3e-6.
  The replay loop gives each stored transition ~24 real gradient samples once
  the 500k buffer is full (N=32 times used, 4x batch-size accounting during
  refill). Erosion onset at 8.50M coincided with the buffer reaching 500k and
  the beta 4->1 switch. The fix reduces N from 32 to 8, cutting the marginal
  sample rate from ~24 to ~6 per generated frame while leaving LR pinned.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\test_v5_replay_fix.py
"""

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from trackmania_rl.utilities import from_exponential_schedule

FROZEN_HASH = "05E4C65B8FAA360EA816465D4F0F095423C843ED339FDFFDB77FD89FFCB5C0CB"
N_EXPECTED = 8
LR_CEILING = 5e-6
LR_FRAMES = (9_000_000, 9_650_000, 10_000_000, 11_000_000, 11_500_000, 13_000_000, 15_500_000)


def _load():
    try:
        from config_files import config_v5_replay as cfg
    except ImportError as exc:
        raise AssertionError(f"config_v5_replay.py missing: {exc}")
    return cfg


def test_reuse_reduced():
    cfg = _load()
    n = int(cfg.number_times_single_memory_is_used_before_discard)
    assert n == N_EXPECTED, f"reuse N is {n}, expected {N_EXPECTED} (was 32)"


def test_lr_still_pinned():
    cfg = _load()
    for frame in LR_FRAMES:
        lr = from_exponential_schedule(cfg.lr_schedule, frame)
        assert lr <= LR_CEILING, f"LR at {frame} is {lr:.3g} > {LR_CEILING:.3g}"


def test_run_name_unchanged():
    cfg = _load()
    assert cfg.run_name == "a13_iqn_v5", f"run_name is {cfg.run_name!r}"


def test_frozen_deliverables_untouched():
    for name in ("config.py", "config_copy.py", "config_v5_finetune.py"):
        path = ROOT / "config_files" / name
        assert hashlib.sha256(path.read_bytes()).hexdigest().upper() == FROZEN_HASH, f"{name} changed"


def _source_without_block(path, key):
    lines, skipping = [], False
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if s.startswith(key + " ="):
            skipping = True
            continue
        if skipping:
            if s == "]":
                skipping = False
            continue
        if s.startswith("#") or not s:
            continue
        lines.append(s)
    return lines


def test_only_reuse_differs_from_stable_config():
    stable = ROOT / "config_files" / "config_v5_stable.py"
    replay = ROOT / "config_files" / "config_v5_replay.py"
    assert replay.exists(), "config_v5_replay.py missing"
    a = _source_without_block(stable, "number_times_single_memory_is_used_before_discard")
    b = _source_without_block(replay, "number_times_single_memory_is_used_before_discard")
    assert a == b, "config_v5_replay.py differs from config_v5_stable.py outside the reuse knob"


if __name__ == "__main__":
    tests = [
        test_reuse_reduced,
        test_lr_still_pinned,
        test_run_name_unchanged,
        test_frozen_deliverables_untouched,
        test_only_reuse_differs_from_stable_config,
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
