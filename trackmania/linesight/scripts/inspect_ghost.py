"""Inspect a ghost or replay file before building a line from it.

What this answers, in the order that decides the plan:

1. Is the ghost's zone sequence monotone? Linesight's zone tracking only ever
   walks forward (game_instance_manager.update_current_zone_idx increments and
   never decrements), so a route that turns around and drives back cannot be
   represented by a line at all. That is the first thing to know about the
   slower checkpoint route.
2. How far does the ghost leave the current racing line, and between which
   zones? The zone tracker tolerates 45 m from the next virtual checkpoint
   (max_allowable_distance_to_virtual_checkpoint, from road_width 90), so a
   shortcut wider than that would stall progress and earn nothing.
3. Does the ghost leave the final-straight corridor (x right of the line by
   more than the 14 m margin) at zones 5450 and above, where the off-track rule
   terminates the rollout with -6? That decides whether the landing needs a
   wider corridor or a reward gate instead of a kill.
4. Where does the ghost fly (height above the line) and where does it land?
   That gives the seed windows for the curriculum.

Usage:
    python scripts/inspect_ghost.py --ghost ghosts/A13-Race_WR_Axell_26.400.Replay.Gbx
    python scripts/inspect_ghost.py --ghost <file> --base A13-Race_0.5m_cl_ext5.npy
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config_files import config_copy  # noqa: E402
from pygbx import Gbx, GbxType  # noqa: E402
from trackmania_rl import map_loader  # noqa: E402
from trackmania_rl.tmi_interaction.game_instance_manager import update_current_zone_idx  # noqa: E402

MAP_PATH = '"A13-Race.Challenge.Gbx"'


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ghost", type=Path, required=True)
    parser.add_argument("--base", type=str, default="A13-Race_0.5m_cl_ext5.npy")
    parser.add_argument("--table-step", type=int, default=100)
    return parser.parse_args()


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


def lateral_offsets(positions, zones, zone_centers):
    """Signed distance from the line at every record, positive = right of it.

    The frame is the same one the corridor and the telemetry use: the right
    vector of the virtual checkpoint just behind the record.
    """
    info = map_loader.precalculate_virtual_checkpoints_information(zone_centers)
    axes = info[3]
    offsets = []
    for position, z in zip(positions, zones):
        idx = min(max(z - 1, 0), len(zone_centers) - 1)
        axis = axes[min(max(z - 2, 0), len(zone_centers) - 1)]
        right = np.array([axis[2], 0.0, -axis[0]], dtype=np.float64)
        norm = np.linalg.norm(right)
        right = right / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0])
        offsets.append(float(np.dot(position - zone_centers[idx], right)))
    return np.array(offsets)


def main():
    args = parse_args()
    base = np.load(ROOT / "maps" / args.base)
    zone_centers = map_loader.load_next_map_zone_centers(args.base, ROOT)
    positions, lap_time, period = load_ghost(args.ghost)

    next_real, max_real = map_loader.sync_virtual_and_real_checkpoints(zone_centers, MAP_PATH)
    max_vcp = float(config_copy.max_allowable_distance_to_virtual_checkpoint)

    zone = 19
    zones = []
    for position in positions:
        zone = update_current_zone_idx(zone, zone_centers, position, max_vcp, next_real, max_real)
        zones.append(zone)
    zones = np.array(zones, dtype=int)

    steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    print(f"file: {args.ghost.name}")
    print(f"lap time: {lap_time:.3f} s, records: {len(positions)}, sample period: {period} ms")
    print(f"path length: {steps.sum():.1f} m, mean speed: {steps.sum() / lap_time:.1f} m/s")
    print(f"zones covered: {zones.min()} to {zones.max()} (the line ends at zone {len(base) - 1})")
    print()

    # 1. Monotonicity.
    drops = np.where(np.diff(zones) < 0)[0]
    backward = int(drops.size)
    print("monotonicity:")
    print(f"  backward steps: {backward}")
    if backward:
        worst = int(np.argmin(np.diff(zones)))
        print(
            f"  biggest backward jump: {int(np.diff(zones)[worst])} zones at record {worst}"
            f" (zone {zones[worst]} -> {zones[worst + 1]})"
        )
        print("  A backward route cannot be represented by a monotone line; it needs a different")
        print("  progress model before it can be trained with Linesight's reward.")
    else:
        print("  the route walks forward only, so a normal line can represent it")
    print()

    # 2. Deviation from the current line, in the same right-vector frame the
    # corridor and the telemetry use.
    offsets = lateral_offsets(positions, zones, zone_centers)
    height = np.array(
        [positions[i][1] - zone_centers[min(max(zones[i] - 1, 0), len(zone_centers) - 1)][1]
         for i in range(len(positions))]
    )

    print("deviation from the current line (positive = right of it):")
    print(f"  lateral: min {offsets.min():.1f} m, max {offsets.max():.1f} m,"
          f" mean {np.abs(offsets).mean():.1f} m")
    print(f"  height:  min {height.min():.1f} m, max {height.max():.1f} m")
    wide = np.abs(offsets) > max_vcp
    if wide.any():
        print(f"  WARNING: {int(wide.sum())} records are more than {max_vcp:.0f} m from the line;"
              " the zone tracker can stall there")
    else:
        print(f"  every record is within the {max_vcp:.0f} m zone-tracking limit")
    print()

    # 3. The final-straight corridor (only applies at zone >= 5450).
    margin = float(getattr(config_copy, "final_straight_corridor_right_margin_m", 14.0))
    left = float(getattr(config_copy, "final_straight_platform_x_center", 370.0)) - float(
        getattr(config_copy, "final_straight_platform_half_width_m", 14.0)
    )
    late = zones >= int(getattr(config_copy, "final_straight_min_zone", 5450))
    if late.any():
        line_x = np.array([
            zone_centers[min(max(z - 1, 0), len(zone_centers) - 1)][0] for z in zones
        ])
        ghost_x = positions[:, 0]
        outside = late & ((ghost_x < left) | (ghost_x > line_x + margin))
        print("final-straight corridor (zones 5450 and above, the only place it is enforced):")
        print(f"  records there: {int(late.sum())}, outside the corridor: {int(outside.sum())}")
        if outside.any():
            print("  first outside at record:",
                  int(np.argmax(outside)),
                  f"(zone {zones[np.argmax(outside)]}, x {ghost_x[np.argmax(outside)]:.1f})")
    print()

    # 4. Where it flies, where it lands.
    airborne = height > 2.0
    print("flight and landing:")
    print(f"  records more than 2 m above the line: {int(airborne.sum())}")
    if airborne.any():
        runs = []
        start = None
        for i, flag in enumerate(airborne):
            if flag and start is None:
                start = i
            elif not flag and start is not None:
                runs.append((start, i - 1))
                start = None
        if start is not None:
            runs.append((start, len(airborne) - 1))
        for lo, hi in runs[:6]:
            print(f"  airborne records {lo} to {hi}: zones {zones[lo]} to {zones[hi]},"
                  f" max height {height[lo:hi + 1].max():.1f} m,"
                  f" x {positions[lo:hi + 1, 0].min():.1f} to {positions[lo:hi + 1, 0].max():.1f}")
    print()

    # 5. The band table, for comparing the route with the current line.
    print(f"  zone    ghost_x   line_x    dx      ghost_y-line_y")
    for z in range(int(zones.min() // args.table_step * args.table_step), int(zones.max()) + 1,
                   args.table_step):
        candidates = np.where(zones == z)[0]
        if candidates.size == 0:
            continue
        i = int(candidates[len(candidates) // 2])
        idx = min(max(z - 1, 0), len(zone_centers) - 1)
        print(
            f"  {z:5d} {positions[i, 0]:9.1f} {zone_centers[idx][0]:8.1f}"
            f" {positions[i, 0] - zone_centers[idx][0]:+7.1f} {height[i]:+12.1f}"
        )


if __name__ == "__main__":
    main()
