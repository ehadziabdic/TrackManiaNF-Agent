"""Walk a ghost through the zone tracker, at a chosen sampling rate.

The game samples the car at 100 Hz, but a ghost stores positions at 10 Hz. The
zone tracker may only pass a real checkpoint while the car is within 12 m of
it, so at 10 Hz a car moving 10 m per sample can enter and leave that window
between two records, and the walk stops for the rest of the lap. This script
interpolates the ghost to a finer rate before walking it, and reports where the
walk stalls and what the car was doing there.

Usage:
    python scripts/walk_ghost_zones.py --ghost ghosts/A13-Race_WR_Axell_26.400.Replay.Gbx
    python scripts/walk_ghost_zones.py --ghost <file> --step-ms 10
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pygbx import Gbx, GbxType  # noqa: E402
from trackmania_rl import map_loader  # noqa: E402
from trackmania_rl.tmi_interaction.game_instance_manager import update_current_zone_idx  # noqa: E402

MAP_PATH = '"A13-Race.Challenge.Gbx"'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ghost", type=Path, required=True)
    parser.add_argument("--base", type=str, default="A13-Race_0.5m_cl_ext5.npy")
    parser.add_argument("--step-ms", type=int, default=10)
    args = parser.parse_args()

    base = np.load(ROOT / "maps" / args.base)
    zone_centers = map_loader.load_next_map_zone_centers(args.base, ROOT)
    max_distance = float(
        __import__("config_files.config_copy", fromlist=["x"]).max_allowable_distance_to_virtual_checkpoint
    )
    next_real, max_real = map_loader.sync_virtual_and_real_checkpoints(zone_centers, MAP_PATH)

    gbx = Gbx(str(args.ghost))
    ghost = min(gbx.get_classes_by_ids([GbxType.CTN_GHOST]), key=lambda g: g.race_time)
    raw = np.array([[r.position.x, r.position.y, r.position.z] for r in ghost.records])
    period = ghost.sample_period
    t_raw = np.arange(len(raw)) * period
    t_fine = np.arange(0, t_raw[-1] + args.step_ms, args.step_ms)
    pos = np.stack([np.interp(t_fine, t_raw, raw[:, k]) for k in range(3)], axis=1)

    print(f"{args.ghost.name}: {len(raw)} records at {period} ms, interpolated to {len(pos)} at {args.step_ms} ms")
    zone = 19
    zones = []
    for p in pos:
        zone = update_current_zone_idx(zone, zone_centers, p, max_distance, next_real, max_real)
        zones.append(zone)
    zones = np.array(zones)

    print(f"zones reached: {zones.min()} to {zones.max()} (line ends at zone {len(base) - 1})")
    print()
    print("   t(s)     zone      x       y       z   d_next_vcp  d_next_cp  moved_since_prev_s")
    last = zones[0]
    last_change_t = 0.0
    stalls = []
    for i in range(0, len(zones), max(1, len(zones) // 60)):
        idx = min(zones[i] + 1, len(zone_centers) - 1)
        d_vcp = np.linalg.norm(zone_centers[idx] - pos[i])
        d_cp = np.linalg.norm(next_real[zones[i]] - pos[i])
        print(
            f"  {t_fine[i] / 1000:6.2f} {zones[i]:8d} {pos[i,0]:7.1f} {pos[i,1]:7.1f} {pos[i,2]:7.1f}"
            f" {d_vcp:10.2f} {d_cp:11.2f}"
        )
    for i in range(1, len(zones)):
        if zones[i] != zones[i - 1]:
            last_change_t = t_fine[i] / 1000
            last = zones[i]
        elif t_fine[i] / 1000 - last_change_t > 0.4 and (not stalls or stalls[-1][0] != last):
            stalls.append((int(last), t_fine[i] / 1000, pos[i].copy()))
    print()
    if stalls:
        print("the walk stops advancing here:")
        for zone_idx, t, p in stalls[:8]:
            nearest = int(np.argmin(np.linalg.norm(zone_centers - p, axis=1)))
            print(
                f"  zone {zone_idx}, t {t:.2f} s, position ({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f}),"
                f" nearest line index {nearest} ({np.linalg.norm(zone_centers[nearest] - p):.1f} m)"
            )
    else:
        print("the walk never stalls for more than 0.4 s")
    print()
    print(f"final zone {zones[-1]}, furthest {zones.max()}, at t {t_fine[int(np.argmax(zones))] / 1000:.2f} s")


if __name__ == "__main__":
    main()
