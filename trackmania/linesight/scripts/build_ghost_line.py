"""Build a racing line .npy from a ghost or replay file.

The world record for a map is a ghost file: it holds the recorded positions of
the fastest lap ever driven on that map. The community ghosts are not in the
map's own .Gbx on this machine, so they have to be fetched (the game downloads
the best ghost by itself when the map's ghost browser is opened) and then this
script turns the ghost into a line that the agent is rewarded for following.

The zone of every recorded position is computed the way the game computes it
(the same sequential walk over the virtual checkpoints, with the real
checkpoint constraint), because matching the two paths by arc length does not
work: the line runs 241 m past the arch and is a smoothed centre line, so its
length is 8 percent longer than the driven path.

Zone numbering: the loaded line adds
`n_zone_centers_extrapolate_before_start_of_map` (20) points before the saved
.npy, and `inspect_ghost.py` prints zones in that loaded numbering. A row in
the saved .npy is therefore `loaded_zone - 20`. The script converts once, in
`apply_lateral_replacement`; the old `row = zone - 1` applied the lateral
profile one preamble early, a 10 m shift at 0.5 m spacing.

A ghost that drives the same route but a different horizontal path is handled
by `ghost_position_by_zone` + `apply_path_replacement`: the ghost's x and z are
copied at every base zone, so the zone numbering (and the finish zone) stay
those of the base line, while the height stays the base line's. The height is
deliberately not replaced: the final-straight rules use the line's height as
the ground reference, and a car below the line is off-track. `install_v5_line.py`
uses this path. The older x-only replacement below is the simple case where the
route runs along z and world x is the lateral axis.

Usage:
    python scripts/build_ghost_line.py --ghost <file.Replay.Gbx> --out maps/A13-Race_0.5m_cl_ext7.npy
    python scripts/build_ghost_line.py --ghost <file> --out ... --report
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from trackmania_rl import map_loader  # noqa: E402
from trackmania_rl.tmi_interaction.game_instance_manager import update_current_zone_idx  # noqa: E402
from config_files import config_copy  # noqa: E402

MAP_PATH = '"A13-Race.Challenge.Gbx"'


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ghost", type=Path, required=True, help="a .Replay.Gbx or .Gbx holding a ghost")
    parser.add_argument("--out", type=Path, required=True, help="the line .npy to write")
    parser.add_argument("--base", type=str, default="A13-Race_0.5m_cl_ext5.npy", help="the line to start from")
    parser.add_argument(
        "--replace-from",
        type=int,
        default=4400,
        help="first loaded zone to replace (the numbering inspect_ghost.py prints)",
    )
    parser.add_argument(
        "--replace-to",
        type=int,
        default=5900,
        help="last loaded zone to replace, exclusive",
    )
    parser.add_argument("--blend", type=int, default=200, help="the blend length in zones")
    parser.add_argument("--report", action="store_true", help="print the comparison with the base line")
    return parser.parse_args()


def ghost_records(ghost_path: Path):
    """The recorded positions of the ghost and its lap time."""
    from pygbx import Gbx, GbxType

    gbx = Gbx(str(ghost_path))
    ghosts = gbx.get_classes_by_ids([GbxType.CTN_GHOST])
    if not ghosts:
        raise SystemExit(f"no ghost inside {ghost_path}")
    ghost = min(ghosts, key=lambda g: g.race_time)
    positions = np.array([[r.position.x, r.position.y, r.position.z] for r in ghost.records], dtype=np.float64)
    print(
        f"ghost: race time {ghost.race_time / 1000:.3f} s, {len(positions)} records,"
        f" sample period {ghost.sample_period} ms"
    )
    return positions, ghost.race_time / 1000.0


def zones_of_positions(positions, zone_centers):
    """The zone index of every recorded position, the way the game computes it."""
    next_real_checkpoint_positions, max_allowable_distance = map_loader.sync_virtual_and_real_checkpoints(
        zone_centers, MAP_PATH
    )
    max_distance = float(config_copy.max_allowable_distance_to_virtual_checkpoint)
    zone = 19
    zones = []
    for position in positions:
        zone = update_current_zone_idx(
            zone,
            zone_centers,
            position,
            max_distance,
            next_real_checkpoint_positions,
            max_allowable_distance,
        )
        zones.append(zone)
    return np.array(zones, dtype=int)


def zone_preamble() -> int:
    """How many extrapolated zone centers the loaded line adds before the .npy."""
    return int(config_copy.n_zone_centers_extrapolate_before_start_of_map)


def ghost_lateral_by_zone(zones, xs, zone_count: int) -> np.ndarray:
    """The ghost's lateral coordinate at every loaded zone index.

    `zone_count` is the length of the loaded zone centers, not of the saved
    .npy: zones above the last recorded zone keep the last recorded value.
    """
    order = np.argsort(zones, kind="stable")
    sorted_zones = zones[order]
    sorted_x = xs[order]
    unique_zones, first_index = np.unique(sorted_zones, return_index=True)
    return np.interp(np.arange(zone_count), unique_zones, sorted_x[first_index])


def apply_lateral_replacement(
    line: np.ndarray,
    ghost_x_by_zone: np.ndarray,
    replace_from: int,
    replace_to: int,
    blend: int,
    preamble: int,
) -> np.ndarray:
    """Replace the lateral coordinate in [replace_from, replace_to) loaded zones.

    Only coordinate 0 (lateral) changes. Coordinate 1 (height) and coordinate 2
    (along-track) stay those of the base line, so the real checkpoints and the
    finish zone do not move. The blend ramps the weight from 0 at the region
    edges to 1 inside, which keeps the untouched base line continuous with the
    replaced part.
    """
    out = line.copy()
    replace_from = max(int(replace_from), 0)
    replace_to = min(int(replace_to), len(ghost_x_by_zone))

    def blend_weight(zone: int) -> float:
        if zone < replace_from or zone >= replace_to:
            return 0.0
        if blend > 0 and zone < replace_from + blend:
            return (zone - replace_from) / blend
        if blend > 0 and zone > replace_to - blend:
            return (replace_to - zone) / blend
        return 1.0

    for row in range(max(0, replace_from - preamble), min(len(out), replace_to - preamble)):
        zone = row + preamble
        weight = blend_weight(zone)
        if weight <= 0.0:
            continue
        out[row, 0] += weight * (ghost_x_by_zone[zone] - out[row, 0])
    return out


def ghost_position_by_zone(zones, positions, zone_count: int) -> np.ndarray:
    """The ghost's recorded position at every loaded zone index.

    `positions` is (n_records, 3). `zone_count` is the length of the loaded
    zone centers, not of the saved .npy: zones above the last recorded zone
    keep the last recorded position. Where several records share a zone the
    first one wins; zones with no record are interpolated linearly.
    """
    order = np.argsort(zones, kind="stable")
    sorted_zones = zones[order]
    sorted_positions = positions[order]
    unique_zones, first_index = np.unique(sorted_zones, return_index=True)
    grid = np.arange(zone_count)
    out = np.empty((zone_count, 3), dtype=np.float64)
    for dim in range(3):
        out[:, dim] = np.interp(grid, unique_zones, sorted_positions[first_index, dim])
    return out


def apply_path_replacement(
    line: np.ndarray,
    ghost_position_by_zone: np.ndarray,
    replace_from: int,
    replace_to: int,
    blend: int,
    preamble: int,
    keep_height: bool = True,
) -> np.ndarray:
    """Replace the horizontal path in [replace_from, replace_to) loaded zones.

    Only coordinates 0 (x) and 2 (z) change: both are the ghost's position at
    that zone, so the line follows the ghost's horizontal path while keeping
    the base line's 0.5 m zone spacing. Coordinate 1 (height) stays the base
    line's unless `keep_height` is False, because the final-straight rules use
    the base line's height as the ground reference.

    The blend ramps the weight from 0 at the region edges to 1 inside, which
    keeps the untouched base line continuous with the replaced part.
    """
    out = line.copy()
    replace_from = max(int(replace_from), 0)
    replace_to = min(int(replace_to), len(ghost_position_by_zone))

    def blend_weight(zone: int) -> float:
        if zone < replace_from or zone >= replace_to:
            return 0.0
        if blend > 0 and zone < replace_from + blend:
            return (zone - replace_from) / blend
        if blend > 0 and zone > replace_to - blend:
            return (replace_to - zone) / blend
        return 1.0

    for row in range(max(0, replace_from - preamble), min(len(out), replace_to - preamble)):
        zone = row + preamble
        weight = blend_weight(zone)
        if weight <= 0.0:
            continue
        out[row, 0] += weight * (ghost_position_by_zone[zone, 0] - out[row, 0])
        out[row, 2] += weight * (ghost_position_by_zone[zone, 2] - out[row, 2])
        if not keep_height:
            out[row, 1] += weight * (ghost_position_by_zone[zone, 1] - out[row, 1])
    return out


def build_line(ghost_path: Path, out_path: Path, base_name: str, replace_from: int, replace_to: int, blend: int):
    base = np.load(ROOT / "maps" / base_name)
    zone_centers = map_loader.load_next_map_zone_centers(base_name, ROOT)
    positions, lap_time = ghost_records(ghost_path)

    zones = zones_of_positions(positions, zone_centers)
    print(f"the ghost covers zones {zones.min()} to {zones.max()}")

    ghost_x_by_zone = ghost_lateral_by_zone(zones, positions[:, 0], len(zone_centers))
    line = apply_lateral_replacement(
        base, ghost_x_by_zone, replace_from, replace_to, blend, zone_preamble()
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, line)
    print(f"written {out_path} ({line.shape[0]} rows)")
    print(f"ghost lap time: {lap_time:.3f} s")
    return line, base, lap_time


def report(line, base, lap_time, out_path: Path):
    preamble = zone_preamble()
    new_zone_centers = map_loader.load_next_map_zone_centers(out_path.name, ROOT)
    finish_idx = map_loader.find_finish_zone_idx(new_zone_centers, MAP_PATH)
    steps = np.linalg.norm(np.diff(line[100:5900], axis=0), axis=1)
    print()
    print(f"finish zone index with the new line: {finish_idx} (it must be 5872)")
    print(f"zone spacing: min {steps.min():.3f} max {steps.max():.3f} mean {steps.mean():.3f} m")
    print()
    print("  zone    row    ext5_x   new_x    difference")
    for zone in range(4400, 5900, 100):
        row = zone - preamble
        print(f"  {zone:5d} {row:5d} {base[row][0]:8.1f} {line[row][0]:7.1f} {line[row][0] - base[row][0]:9.1f}")


def main():
    args = parse_args()
    line, base, lap_time = build_line(
        args.ghost, args.out, args.base, args.replace_from, args.replace_to, args.blend
    )
    if args.report:
        report(line, base, lap_time, args.out)


if __name__ == "__main__":
    main()
