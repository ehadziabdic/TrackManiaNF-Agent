"""Plain-assert tests for the Phase C checkpoint snapshot rotator.

Why this exists: the learner overwrites save/<run>/weights1.torch and friends
every 5 minutes, so the checkpoint of the minutes before a collapse is gone.
On 2026-11-11 the policy collapsed at about 21:30 and the only checkpoint left
was the broken one from 21:52. The rotator keeps timestamped copies so a
collapse costs minutes instead of the whole run.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\test_snapshot_rotator.py
"""

import joblib
import shutil
import sys
import tempfile
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from snapshot_rotator import (  # noqa: E402
    SNAPSHOT_FILES,
    copy_snapshot,
    files_are_stale,
    prune_snapshots,
    verify_snapshot,
)

FOLDER_NAMES = ("weights1.torch", "weights2.torch", "optimizer1.torch", "scaler.torch", "accumulated_stats.joblib")


def _make_save_dir(root: Path) -> Path:
    save_dir = root / "save"
    save_dir.mkdir(parents=True, exist_ok=True)
    for name in FOLDER_NAMES:
        if name.endswith(".joblib"):
            joblib.dump({"cumul_number_frames_played": 1}, save_dir / name)
        else:
            torch.save({"weight": torch.zeros(2)}, save_dir / name)
    return save_dir


def test_snapshot_file_list_is_the_five_checkpoint_files():
    assert set(SNAPSHOT_FILES) == set(FOLDER_NAMES), SNAPSHOT_FILES


def test_files_are_stale_is_false_when_a_file_is_missing():
    with tempfile.TemporaryDirectory() as tmp:
        save_dir = Path(tmp)
        (save_dir / "weights1.torch").write_bytes(b"x")
        assert not files_are_stale(save_dir, SNAPSHOT_FILES, min_age_s=0.0)


def test_files_are_stale_is_false_while_a_file_is_being_written():
    with tempfile.TemporaryDirectory() as tmp:
        save_dir = _make_save_dir(Path(tmp))
        assert files_are_stale(save_dir, SNAPSHOT_FILES, min_age_s=0.0)
        assert not files_are_stale(save_dir, SNAPSHOT_FILES, min_age_s=3600.0)


def test_copy_snapshot_copies_every_file():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        save_dir = _make_save_dir(root)
        dst = root / "snapshots" / "20261112_000000"
        copied = copy_snapshot(save_dir, dst)
        assert len(copied) == len(SNAPSHOT_FILES), copied
        for name in SNAPSHOT_FILES:
            assert (dst / name).exists(), name


def test_verify_snapshot_accepts_a_good_snapshot():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        save_dir = _make_save_dir(root)
        dst = root / "snapshots" / "20261112_000000"
        copy_snapshot(save_dir, dst)
        assert verify_snapshot(dst), "a freshly written snapshot must verify"


def test_verify_snapshot_rejects_a_corrupt_snapshot():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        save_dir = _make_save_dir(root)
        dst = root / "snapshots" / "20261112_000000"
        copy_snapshot(save_dir, dst)
        (dst / "weights1.torch").write_bytes(b"not a torch file")
        assert not verify_snapshot(dst), "a corrupt snapshot must be rejected"


def test_prune_keeps_the_newest_snapshots():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "snapshots"
        for stamp in ("20261111_200000", "20261111_210000", "20261111_220000", "20261111_230000"):
            (root / stamp).mkdir(parents=True)
            (root / stamp / "weights1.torch").write_bytes(b"x")
        removed = prune_snapshots(root, keep=2)
        assert removed == 2, removed
        remaining = sorted(p.name for p in root.iterdir())
        assert remaining == ["20261111_220000", "20261111_230000"], remaining


def test_prune_keeps_everything_when_keep_is_large():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "snapshots"
        for stamp in ("a", "b"):
            (root / stamp).mkdir(parents=True)
        assert prune_snapshots(root, keep=10) == 0
        assert len(list(root.iterdir())) == 2


def test_prune_on_a_missing_folder_is_not_a_crash():
    with tempfile.TemporaryDirectory() as tmp:
        assert prune_snapshots(Path(tmp) / "nothing", keep=4) == 0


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
