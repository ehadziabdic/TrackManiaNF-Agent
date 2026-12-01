"""Build a reference line retargeted to the 32.33 s reference lap.

Why: the policy faithfully follows the reference line, and the reference line
is not the racing line. Two regions were measured as wrong:

  - the tube (zones 5000-5150): our line x=369 while the reference lap runs
    x=357, and the boost section (5500-5700): our line x=366 while the
    reference lap runs x=380. The policy is taught the inner lane, drifts left
    on the final straight and hits the left barrier at zone 5771.
  - the jump landing (zones 3400-4100): our line x=654 while the reference lap
    runs x=646-649 and the ramp edge is at x=639-641. The policy flies 14 m
    left of our line and hits that edge: three Phase A rollouts lost 47, 51
    and 96 m/s in a single frame at x 640-641.

Only the lateral coordinate is taken from the reference lap. Its height is not:
the fast lap flies up to 8.9 m above the road in the descent, and a line that
floats above the road would make a grounded car look like it is falling off
the world. Its along-track coordinate is not either: the reference lap's z
sits up to 12 m from ours at the same zone, which would move the finish arch
from zone 5872 to 5886.

Usage:
    python scripts/build_fast_line.py --out A13-Race_0.5m_cl_ext6.npy
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from trackmania_rl import map_loader  # noqa: E402

SOURCE = ROOT / "maps" / "A13-Race_0.5m_cl_ext4.npy"
REPLAY = ROOT / "logs" / "telemetry" / "best_32330_replay.jsonl"
MAP_PATH = '"A13-Race.Challenge.Gbx"'
BLEND = 200

# (region start, region end) in zone indices. Outside these the source line is
# kept, because the map's checkpoints (start at zone 30, middle at 1343, the
# arch at 5872) constrain the line where they are.
REGIONS = [
    (3400, 4100),   # jump landing: the reference lap runs x 646-649, the ramp edge is at 639-641
    (4400, 5900),   # final sector: the tube and the boost section
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="A13-Race_0.5m_cl_ext6.npy")
    parser.add_argument("--source", type=str, default=SOURCE.name)
    return parser.parse_args()


def main():
    args = parse_args()
    source = ROOT / "maps" / args.source
    out_path = ROOT / "maps" / args.out
    line = np.load(source).copy()
    print(f"source {source.name}: {line.shape}")

    rows = []
    for raw in open(REPLAY, encoding="utf-8"):
        raw = raw.strip()
        if raw:
            rows.extend(json.loads(raw).get("rows") or [])
    by_zone = {}
    for r in rows:
        by_zone.setdefault(int(r["zone"]), []).append(r)
    zones = sorted(by_zone)
    zone_array = np.array(zones, dtype=float)
    fast_x = np.array([np.mean([p["pos"][0] for p in by_zone[z]]) for z in zones])
    print(f"reference lap: {len(zones)} zones from {int(zone_array.min())} to {int(zone_array.max())}")

    def fast_at(zone: float) -> float:
        return float(np.interp(zone, zone_array, fast_x))

    def weight(zone: int) -> float:
        w = 0.0
        for lo, hi in REGIONS:
            start = lo - BLEND
            end = hi + BLEND
            if zone <= start or zone >= end:
                continue
            if zone < lo:
                w = max(w, (zone - start) / (lo - start))
            elif zone > hi:
                w = max(w, (end - zone) / (end - hi))
            else:
                w = max(w, 1.0)
        return w

    max_dev = 0.0
    max_dev_zone = 0
    for row in range(line.shape[0]):
        zone = row + 1
        w = weight(zone)
        if w <= 0.0:
            continue
        old = line[row].copy()
        fx = fast_at(zone)
        line[row] = np.array([old[0] + w * (fx - old[0]), old[1], old[2]])
        dev = float(np.linalg.norm(line[row] - old))
        if dev > max_dev:
            max_dev = dev
            max_dev_zone = zone

    print(f"largest single-row deviation from the source line: {max_dev:.2f} m at zone {max_dev_zone}")

    print()
    print("zone    source_x  new_x    fast_x")
    for zone in list(range(3300, 4201, 100)) + list(range(4400, 5901, 100)):
        row = zone - 1
        if row >= line.shape[0]:
            break
        print(f"{zone:5d} {np.load(source)[row][0]:9.2f} {line[row][0]:7.2f} {fast_at(zone):9.2f}")

    np.save(out_path, line)
    print()
    print("written:", out_path)

    zone_centers = map_loader.load_next_map_zone_centers(out_path.name, ROOT)
    finish_idx = map_loader.find_finish_zone_idx(zone_centers, MAP_PATH)
    arch = np.array([368.0, 168.0, 304.0])
    steps = np.linalg.norm(np.diff(zone_centers[100:5900], axis=0), axis=1)
    print("finish zone index:", finish_idx)
    print("distance from the line at the finish zone to the arch: %.2f m" % float(
        np.linalg.norm(zone_centers[finish_idx] - arch)
    ))
    print("zone spacing: min %.3f max %.3f mean %.3f" % (steps.min(), steps.max(), steps.mean()))


if __name__ == "__main__":
    main()
