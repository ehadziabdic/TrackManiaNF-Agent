"""Rotate timestamped copies of the training checkpoint.

Why: the learner overwrites save/<run>/weights1.torch, weights2.torch,
optimizer1.torch, scaler.torch and accumulated_stats.joblib every five
minutes. When the policy collapsed on 2026-11-11 the only checkpoint left on
disk was the broken one, so the state of the network in the minutes before the
collapse could not be inspected at all. This rotator keeps a rolling history
of snapshots so a collapse costs minutes instead of the whole run, and so the
drift can be measured weight by weight.

The learner writes the five files one after another without a lock, so a copy
that starts while a save is in flight can catch a half written file. Two
guards handle that: the copy only starts when every source file has been
quiet for a few seconds, and the finished snapshot is verified by loading it
before it is kept.

Usage:
    python scripts/snapshot_rotator.py --run-name a13_iqn_v2 --interval 900 --keep 24

The defaults come from config_files/config.py (snapshot_interval_s and
snapshot_keep) when they are not given on the command line.
"""

import argparse
import shutil
import sys
import time
from pathlib import Path

import joblib
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config_files import config_copy  # noqa: E402

SNAPSHOT_FILES = (
    "weights1.torch",
    "weights2.torch",
    "optimizer1.torch",
    "scaler.torch",
    "accumulated_stats.joblib",
)


def files_are_stale(src_dir, files=SNAPSHOT_FILES, min_age_s: float = 3.0) -> bool:
    """True when every source file exists and was last written at least min_age_s ago.

    Args:
        src_dir: the folder holding the checkpoint files.
        files: the file names to check.
        min_age_s: how long a file must be untouched to count as safe to copy.

    Returns:
        True when it is safe to copy the folder.
    """
    src_dir = Path(src_dir)
    now = time.time() if min_age_s > 0 else None
    for name in files:
        path = src_dir / name
        if not path.exists():
            return False
        try:
            # min_age_s <= 0 means "no freshness requirement". Comparing
            # against the clock there is a race: a file written in the same
            # instant can have an mtime a hair in the future, and the function
            # would then report a complete checkpoint as still being written.
            if now is not None and now - path.stat().st_mtime < min_age_s:
                return False
        except OSError:
            return False
    return True


def copy_snapshot(src_dir, dst_dir, files=SNAPSHOT_FILES):
    """Copy the checkpoint files into dst_dir.

    Args:
        src_dir: the folder holding the checkpoint files.
        dst_dir: the snapshot folder to create.
        files: the file names to copy.

    Returns:
        The list of copied file names.
    """
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in files:
        shutil.copy2(src_dir / name, dst_dir / name)
        copied.append(name)
    return copied


def verify_snapshot(snapshot_dir) -> bool:
    """True when the snapshot can be loaded back.

    A snapshot that was copied while the learner was writing is not usable,
    so it is checked before it is kept.
    """
    snapshot_dir = Path(snapshot_dir)
    try:
        torch.load(snapshot_dir / "weights1.torch", map_location="cpu", weights_only=False)
        joblib.load(snapshot_dir / "accumulated_stats.joblib")
    except Exception as exc:  # noqa: BLE001 - any failure means the copy is bad
        print(f"snapshot {snapshot_dir} is not usable: {type(exc).__name__}: {exc}")
        return False
    return True


def prune_snapshots(snapshot_root, keep: int) -> int:
    """Delete the oldest snapshots, keeping the newest keep of them.

    Args:
        snapshot_root: the folder that holds the timestamped snapshot folders.
        keep: how many snapshots to keep. Zero removes them all.

    Returns:
        The number of removed snapshot folders.
    """
    snapshot_root = Path(snapshot_root)
    if not snapshot_root.exists():
        return 0
    folders = sorted([p for p in snapshot_root.iterdir() if p.is_dir()])
    if keep <= 0:
        removed = 0
        for folder in folders:
            shutil.rmtree(folder, ignore_errors=True)
            removed += 1
        return removed
    removed = 0
    for folder in folders[:-keep] if len(folders) > keep else []:
        shutil.rmtree(folder, ignore_errors=True)
        removed += 1
    return removed


def snapshot_root_for(run_name: str) -> Path:
    return ROOT / "save" / "_snapshots" / run_name


def take_snapshot(save_dir, snapshot_root, files=SNAPSHOT_FILES, min_age_s: float = 3.0):
    """Take one snapshot if the source folder is quiet enough.

    Returns:
        The path of the snapshot folder, or None when no snapshot was taken.
    """
    save_dir = Path(save_dir)
    snapshot_root = Path(snapshot_root)
    if not files_are_stale(save_dir, files, min_age_s=min_age_s):
        return None
    stamp = time.strftime("%Y%m%d_%H%M%S")
    destination = snapshot_root / stamp
    copy_snapshot(save_dir, destination, files)
    if not verify_snapshot(destination):
        shutil.rmtree(destination, ignore_errors=True)
        return None
    return destination


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--interval", type=int, default=None)
    parser.add_argument("--keep", type=int, default=None)
    parser.add_argument("--once", action="store_true", help="take a single snapshot and exit")
    return parser.parse_args()


def main():
    args = parse_args()
    run_name = args.run_name or config_copy.run_name
    interval = args.interval or int(getattr(config_copy, "snapshot_interval_s", 900))
    keep = args.keep if args.keep is not None else int(getattr(config_copy, "snapshot_keep", 24))

    save_dir = ROOT / "save" / run_name
    snapshot_root = snapshot_root_for(run_name)
    snapshot_root.mkdir(parents=True, exist_ok=True)
    print(f"snapshot rotator: run {run_name}, every {interval} s, keeping {keep}", flush=True)
    print(f"snapshot rotator: source {save_dir}", flush=True)
    print(f"snapshot rotator: target {snapshot_root}", flush=True)

    while True:
        if args.once:
            destination = take_snapshot(save_dir, snapshot_root)
            print(f"snapshot: {destination}" if destination else "snapshot: skipped (source is being written)")
            return
        time.sleep(interval)
        destination = take_snapshot(save_dir, snapshot_root)
        if destination is not None:
            removed = prune_snapshots(snapshot_root, keep)
            print(f"{time.strftime('%H:%M:%S')} snapshot {destination.name} taken, {removed} old removed", flush=True)
        else:
            print(f"{time.strftime('%H:%M:%S')} snapshot skipped (source is being written)", flush=True)


if __name__ == "__main__":
    main()
