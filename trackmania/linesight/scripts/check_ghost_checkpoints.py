"""Check a ghost against the map's real checkpoints.

`sync_virtual_and_real_checkpoints` only lets the zone tracker advance past a
virtual checkpoint when the car is within 12 m of the real checkpoint block.
That is what makes the tracker stall on a line that passes a gate wide. This
script prints, for every real checkpoint, its position, the nearest line point,
and how close the ghost actually came to it.

Usage:
    python scripts/check_ghost_checkpoints.py --ghost ghosts/A13-Race_WR_Axell_26.400.Replay.Gbx
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pygbx import Gbx, GbxType  # noqa: E402
from trackmania_rl import map_loader  # noqa: E402

MAP_PATH = '"A13-Race.Challenge.Gbx"'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ghost", type=Path, required=True)
    parser.add_argument("--base", type=str, default="A13-Race_0.5m_cl_ext5.npy")
    args = parser.parse_args()

    base = np.load(ROOT / "maps" / args.base)
    zone_centers = map_loader.load_next_map_zone_centers(args.base, ROOT)
    checkpoints = map_loader.get_checkpoint_positions_from_gbx_cached(MAP_PATH)
    print(f"{len(checkpoints)} real checkpoints")

    gbx = Gbx(str(args.ghost))
    ghost = min(gbx.get_classes_by_ids([GbxType.CTN_GHOST]), key=lambda g: g.race_time)
    positions = np.array([[r.position.x, r.position.y, r.position.z] for r in ghost.records])
    period = ghost.sample_period

    print("\n  cp        x        y        z   nearest_index  zone  line_dist  ghost_dist  ghost_t")
    for k, cp in enumerate(checkpoints):
        dists = np.linalg.norm(zone_centers - cp, axis=1)
        idx = int(np.argmin(dists))
        ghost_d = np.linalg.norm(positions - cp, axis=1)
        i = int(np.argmin(ghost_d))
        print(
            f"  {k:2d} {cp[0]:8.1f} {cp[1]:8.1f} {cp[2]:8.1f} {idx:13d} {idx - 19:6d}"
            f" {dists[idx]:9.2f} {ghost_d[i]:10.2f} {i * period / 1000:8.2f}"
        )

    print("\nline indices whose stored checkpoint position is the real gate:")
    next_pos, max_dist = map_loader.sync_virtual_and_real_checkpoints(zone_centers, MAP_PATH)
    for k, cp in enumerate(checkpoints):
        idx = int(np.argmin(np.linalg.norm(next_pos - cp, axis=1)))
        print(f"  cp {k}: bound to line index {idx} (zone {idx - 19}), distance {max_dist[idx]}")


if __name__ == "__main__":
    main()
