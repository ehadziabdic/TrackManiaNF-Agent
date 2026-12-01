"""Build a racing line from a ghost that drives its own route.

`build_ghost_line.py` only retargets the lateral coordinate of an existing
line, which is right when the ghost drives the same route. The A13 world
record does not: it leaves the reference route after the Great Ramp and lands
on the final sector, so its line has to be built from its own recorded path.

The ghost is resampled to a 0.5 m polyline with the project's own
`extract_cp_distance_interval`, the same function the original Linesight maps
were built with. The line keeps the ghost's height: the jump is part of the
route, so the virtual checkpoints must go through the air with it.

Usage:
    python scripts/build_wr_line.py --ghost ghosts/A13-Race_WR_Axell_26.400.Replay.Gbx --out maps/A13-Race_0.5m_cl_wr.npy
    python scripts/build_wr_line.py --ghost <file> --out <file> --report
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pygbx import Gbx, GbxType  # noqa: E402
from config_files import config_copy  # noqa: E402
from trackmania_rl import geometry, map_loader  # noqa: E402

MAP_PATH = '"A13-Race.Challenge.Gbx"'
ARCH = np.array([368.0, 168.0, 304.0])


def ghost_path(path: Path):
    """The recorded positions up to and including the finish record."""
    gbx = Gbx(str(path))
    ghosts = gbx.get_classes_by_ids([GbxType.CTN_GHOST])
    if not ghosts:
        raise SystemExit(f"no ghost inside {path}")
    ghost = min(ghosts, key=lambda g: g.race_time)
    positions = np.array(
        [[r.position.x, r.position.y, r.position.z] for r in ghost.records], dtype=np.float64
    )
    period = ghost.sample_period
    # round() alone stops one record before the arch: on the WR ghost that is
    # 18.3 m away, outside the 12 m checkpoint tolerance. +1 keeps the record at
    # race_time, which is 9.85 m from the arch.
    n_keep = int(round(ghost.race_time / period)) + 1
    n_keep = min(n_keep, len(positions))
    return positions[:n_keep], ghost.race_time / 1000.0, period


def build(ghost_file: Path, out_file: Path, spacing: float):
    positions, lap_time, period = ghost_path(ghost_file)
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    print(
        f"ghost {ghost_file.name}: race {lap_time:.3f} s, {len(positions)} records at {period} ms,"
        f" path {steps.sum():.1f} m"
    )

    # extract_cp_distance_interval writes maps/map.npy under base_dir; give it
    # a scratch directory so it cannot overwrite the project's map line.
    scratch = ROOT / "maps" / "_wr_scratch"
    if scratch.exists():
        shutil.rmtree(scratch)
    (scratch / "maps").mkdir(parents=True)
    line = geometry.extract_cp_distance_interval(list(positions), spacing, scratch)
    line = np.asarray(line, dtype=np.float64)
    shutil.rmtree(scratch)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_file, line)
    print(f"written {out_file}: {line.shape[0]} points")

    spacing_measured = np.linalg.norm(np.diff(line, axis=0), axis=1)
    print(
        f"spacing: min {spacing_measured.min():.3f} max {spacing_measured.max():.3f}"
        f" mean {spacing_measured.mean():.3f} m"
    )
    print(f"start {line[0]}, end {line[-1]}, distance end to arch {np.linalg.norm(line[-1] - ARCH):.2f} m")

    zone_centers = map_loader.load_next_map_zone_centers(out_file.name, ROOT)
    finish_idx = map_loader.find_finish_zone_idx(zone_centers, MAP_PATH)
    print(f"finish zone index {finish_idx}, distance to arch {np.linalg.norm(zone_centers[finish_idx] - ARCH):.2f} m")

    next_real, max_real = map_loader.sync_virtual_and_real_checkpoints(zone_centers, MAP_PATH)
    print("checkpoint binding (real zones only):")
    checkpoints = map_loader.get_checkpoint_positions_from_gbx_cached(MAP_PATH)
    last_real = len(zone_centers) - config_copy.n_zone_centers_extrapolate_after_end_of_map - 1
    real_zone_centers = zone_centers[: last_real + 1]
    for k, checkpoint in enumerate(checkpoints):
        dists = np.linalg.norm(real_zone_centers - checkpoint, axis=1)
        idx = int(dists.argmin())
        print(
            f"  cp {k} at {checkpoint}, nearest real index {idx}, distance {dists[idx]:.2f} m,"
            f" tolerance {max_real[idx]:.1f} m"
        )

    # The line must stay close to the ghost that created it.
    nearest = np.array(
        [np.min(np.linalg.norm(zone_centers - p, axis=1)) for p in positions], dtype=float
    )
    print(
        f"ghost to line: mean {nearest.mean():.3f} m, max {nearest.max():.3f} m at record"
        f" {int(nearest.argmax())}"
    )
    return line, positions, lap_time, finish_idx


def report(line: np.ndarray, ghost_positions: np.ndarray):
    print()
    print("first and last rows:")
    for i in (0, 1, 2, len(line) - 3, len(line) - 2, len(line) - 1):
        print(f"  {i:5d} {line[i][0]:8.2f} {line[i][1]:8.2f} {line[i][2]:8.2f}")

    ext5 = np.load(ROOT / "maps" / "A13-Race_0.5m_cl_ext5.npy")
    print()
    print(f"ext5 rows {ext5.shape[0]}, world record line rows {line.shape[0]}, difference {ext5.shape[0] - line.shape[0]}")
    print("distance from the new line to ext5 at fractions of the new line:")
    for frac in (0.0, 0.25, 0.5, 0.75, 0.9, 0.98):
        i = min(int(frac * (len(line) - 1)), len(line) - 1)
        j = int(frac * (len(ext5) - 1))
        d = np.linalg.norm(line[i] - ext5[j])
        print(f"  {frac:4.2f}  new {line[i]}  ext5 {ext5[j]}  distance {d:.1f} m")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ghost", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--spacing", type=float, default=0.5)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    line, positions, lap_time, finish_idx = build(args.ghost, args.out, args.spacing)
    if args.report:
        report(line, positions)


if __name__ == "__main__":
    main()
