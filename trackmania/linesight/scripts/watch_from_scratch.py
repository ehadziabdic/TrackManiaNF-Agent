"""Progress watch for the from-scratch run (a13_iqn_v4).

A from-scratch agent cannot finish a 2.9 km lap in the first hours, so the
finish rate gate is meaningless early on. What matters in that phase is the
curriculum progress, the loss, the gradient numbers and the Bellman error.

Usage:
    python scripts/watch_from_scratch.py --run a13_iqn_v4
"""

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

parser = argparse.ArgumentParser()
parser.add_argument("--run", type=str, default="a13_iqn_v4")
parser.add_argument("--tail", type=int, default=8)
args = parser.parse_args()

folder = ROOT / "tensorboard" / args.run


def load_fresh(folder):
    """Read the event files through a copy.

    The trainer keeps its event file open and writes to it buffered, so the
    modification time can stay frozen for minutes while the file grows. The
    event accumulator decides whether to re-read by that modification time,
    so it serves stale scalars. A copy always has a fresh one.

    The copy keeps the original file name: the event file header records it
    and the accumulator rejects a file whose name does not match.
    """
    events = sorted(folder.glob("events.out.tfevents*"))
    if not events:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        copies = []
        for event in events:
            copy = Path(tmp) / event.name
            shutil.copy2(event, copy)
            copies.append(copy)
        accumulator = EventAccumulator(str(copies[0]))
        for copy in copies[1:]:
            accumulator.add_file(str(copy))
        accumulator.Reload()
        return accumulator


acc = load_fresh(folder)
if acc is None:
    print(f"no event files in {folder}")
    raise SystemExit(1)
tags = acc.Tags().get("scalars", [])


def series(tag):
    if tag not in tags:
        return []
    return acc.Scalars(tag)


def last(tag):
    values = series(tag)
    return values[-1].value if values else None


def show(tag, count=1):
    values = series(tag)
    if not values:
        print(f"  {tag:38s} (not written yet)")
        return None
    tail = values[-count:]
    print(f"  {tag:38s} " + "  ".join(f"{v.value:.6g}" for v in tail))
    return tail[-1].value


print(f"run folder: {folder}")
frames = last("cumul_number_frames_played")
print(f"frames played: {frames:,.0f}" if frames else "frames played: none yet")

zone_tag = next((t for t in tags if t.startswith("single_zone_reached")), None)
if zone_tag:
    zones = [e.value for e in series(zone_tag)]
    if zones:
        print(
            f"curriculum progress: furthest zone {max(zones):.0f}"
            f" ({max(zones) * 0.5:.0f} m of 2930 m),"
            f" last {zones[-1]:.0f}"
        )

print("\nfinish rate (meaningless until the agent can reach the arch):")
for prefix in ("eval_race_finished", "explo_race_finished"):
    tag = next((t for t in tags if t.startswith(prefix)), None)
    if tag:
        values = [e.value for e in series(tag)]
        if values:
            print(f"  {prefix:26s} last 20: {sum(values[-20:]) / len(values[-20:]) * 100:5.1f}% of {len(values[-20:])}")

print("\nlearning:")
for tag in (
    "learning_rate",
    "loss",
    "loss_test",
    "grad_norm_history_median",
    "grad_norm_history_d98",
    "grad_norm_total_mean",
    "grad_norm_clip_scale_mean",
    "td_error_mean_mean",
    "td_error_p90_mean",
    "memory_size",
    "brake_duty_fly_window_A13",
):
    show(tag, args.tail)

print("\nbrake duty in the descent (the leading indicator of the collapse chain):")
tag = "brake_duty_fly_window_A13"
if tag in tags:
    values = [e.value for e in series(tag)]
    if values:
        print(f"  last 20: {sum(values[-20:]) / len(values[-20:]) * 100:.1f}% (the good policy: 36.7 to 38.7%)")
        print(f"  first 100 rollouts: {sum(values[:100]) / len(values[:100]) * 100:.1f}%")
else:
    print("  (the agent has not reached the descent yet)")
