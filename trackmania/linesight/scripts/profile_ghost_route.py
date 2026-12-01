"""Profile a ghost against the current line by nearest line point.

The zone tracker in inspect_ghost.py refuses to advance when the car is more
than 45 m from the next virtual checkpoint, so one wide shortcut stalls it and
every later record is compared with the same stale line point. This script does
not use the tracker at all: for every ghost record it finds the nearest point
of the line in 3D and reports the zone, the distance and the signed lateral and
height offsets there. It answers "where does this route actually go", which is
what decides whether a monotone line can represent it.

Usage:
    python scripts/profile_ghost_route.py --ghost ghosts/A13-Race_WR_Axell_26.400.Replay.Gbx
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pygbx import Gbx, GbxType  # noqa: E402
from trackmania_rl import map_loader  # noqa: E402


def load_ghost(path):
    gbx = Gbx(str(path))
    ghosts = gbx.get_classes_by_ids([GbxType.CTN_GHOST])
    if not ghosts:
        raise SystemExit(f"no ghost inside {path}")
    ghost = min(ghosts, key=lambda g: g.race_time)
    positions = np.array(
        [[r.position.x, r.position.y, r.position.z] for r in ghost.records], dtype=np.float64
    )
    return positions, ghost.race_time / 1000.0, ghost.sample_period


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ghost", type=Path, required=True)
    parser.add_argument("--base", type=str, default="A13-Race_0.5m_cl_ext5.npy")
    parser.add_argument("--every", type=int, default=10)
    args = parser.parse_args()

    base = np.load(ROOT / "maps" / args.base)
    zone_centers = map_loader.load_next_map_zone_centers(args.base, ROOT)
    info = map_loader.precalculate_virtual_checkpoints_information(zone_centers)
    axes = info[3]
    positions, lap_time, period = load_ghost(args.ghost)

    # Nearest line point in 3D, and its zone index (zone = index - 19 because
    # the line loads with 20 extrapolated points in front).
    offsets = zone_centers
    nearest = np.zeros(len(positions), dtype=int)
    for i, p in enumerate(positions):
        nearest[i] = int(np.argmin(np.linalg.norm(offsets - p, axis=1)))

    print(f"file: {args.ghost.name}")
    print(f"lap time {lap_time:.3f} s, records {len(positions)}, period {period} ms")
    print(f"nearest line index range {nearest.min()} to {nearest.max()}")
    print()
    print("  idx   t(s)       x       y       z   zone  dist  lateral  height")
    for i in range(0, len(positions), args.every):
        j = nearest[i]
        axis = axes[min(max(j - 2, 0), len(axes) - 1)]
        right = np.array([axis[2], 0.0, -axis[0]], dtype=np.float64)
        norm = np.linalg.norm(right)
        right = right / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0])
        delta = positions[i] - offsets[j]
        print(
            f"  {i:4d} {i * period / 1000:7.2f} {positions[i,0]:7.1f} {positions[i,1]:7.1f}"
            f" {positions[i,2]:7.1f} {j - 19:6d} {np.linalg.norm(delta):5.1f}"
            f" {np.dot(delta, right):+8.1f} {delta[1]:+7.1f}"
        )
    print()
    # How much of the line the nearest-point mapping covers.
    covered = np.unique(nearest)
    print(f"line indices touched: {len(covered)} of {len(offsets)}")
    gaps = []
    for a, b in zip(covered[:-1], covered[1:]):
        if b - a > 20:
            gaps.append((a, b))
    print(f"gaps over 10 m in the nearest-point mapping: {len(gaps)}")
    for a, b in gaps[:10]:
        print(f"  line index {a} to {b} ({(b - a) * 0.5:.0f} m skipped)")


if __name__ == "__main__":
    main()
