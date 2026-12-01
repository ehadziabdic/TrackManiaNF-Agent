"""Watch a training run from its log file.

Why: on 2026-11-12 17:38 the from-scratch run's TensorBoard event file stopped
parsing (the file kept growing but its tail became unreadable, and the event
accumulator decides whether to re-read by the file's modification time, which
was frozen). The run itself was healthy: it kept training, the losses and the
gradient norms were in the log, and the best laps were in the best_runs folder.
So this reads the log instead.

Usage:
    python scripts/watch_from_log.py --log logs/train_20261112_100742.log --run a13_iqn_v4
"""

import argparse
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BATCH = re.compile(r"^B\s+loss=([0-9.eE+-]+)\s+grad_norm=([0-9.eE+-]+)\s+([0-9.]+)")
RATIO = re.compile(r"^Race time ratio\s+([0-9.eE+-]+)")
NMG = re.compile(r"^ NMG=(\d+)")

parser = argparse.ArgumentParser()
parser.add_argument("--log", type=Path, required=True)
parser.add_argument("--run", type=str, default=None, help="the save folder to read the best laps from")
parser.add_argument("--tail-bytes", type=int, default=4_000_000)
args = parser.parse_args()

data = args.log.read_bytes()
if len(data) > args.tail_bytes:
    data = data[-args.tail_bytes :]
text = data.decode("utf-8", errors="replace")

batches = []
ratios = []
nmg = None
for line in text.splitlines():
    match = BATCH.match(line)
    if match:
        batches.append((float(match.group(1)), float(match.group(2)), float(match.group(3))))
        continue
    match = RATIO.match(line)
    if match:
        ratios.append(float(match.group(1)))
        continue
    match = NMG.match(line)
    if match:
        nmg = int(match.group(1))

print(f"log: {args.log}  ({len(text)} characters read)")
if nmg:
    print(f"memories generated: {nmg:,}")
print(f"batches in the tail: {len(batches):,}")
if batches:
    losses = [b[0] for b in batches]
    norms = [b[1] for b in batches]
    times = [b[2] for b in batches]
    print(
        f"loss: last {losses[-1]:.1f}, mean of the last 100 {sum(losses[-100:]) / min(100, len(losses)):.1f}"
    )
    print(
        f"gradient norm: last {norms[-1]:,.0f}, median of the last 100"
        f" {sorted(norms[-100:])[len(norms[-100:]) // 2]:,.0f}"
    )
    print(f"time per batch: last {times[-1]:.0f} ms, mean {sum(times[-100:]) / min(100, len(times)):.0f} ms")

if ratios:
    # A finished lap has a ratio near the game speed (7 to 10); a rollout that
    # hit a cutoff reports the cutoff duration, so the ratio is roughly twice
    # that. The split at 15 is a rough classification, not a measurement.
    last = ratios[-60:]
    finished = sum(1 for r in last if r < 15)
    print(
        f"race time ratio of the last {len(last)} rollouts: {finished} look like finished laps"
        f" ({finished / len(last) * 100:.0f} percent), {len(last) - finished} look like cutoffs"
    )
    print("  the last ten ratios: " + "  ".join(f"{r:.1f}" for r in ratios[-10:]))

if args.run:
    best = ROOT / "save" / args.run / "best_runs"
    if best.exists():
        laps = sorted(
            (int(p.name.split("_")[1]) * 1000 + int(p.name.split("_")[2]))
            for p in best.iterdir()
            if p.is_dir() and p.name.count("_") == 2 and p.name.split("_")[1].isdigit()
        )
        if laps:
            print(f"best laps saved: {len(laps)}, the best is {min(laps) / 1000:.3f} s, the last ten: "
                  + "  ".join(f"{lap / 1000:.3f}" for lap in laps[-10:]))
