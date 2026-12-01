"""Install the v5 finetune reference line from a ghost.

The finetune lineage (save/a13_iqn_v5) learns from scratch on a full-lap
reference line taken from a ghost that drives the normal A13 route. This
script is the gate between a ghost file and that lineage:

1. It reads the ghost's embedded track header and requires the A13 map
   (UID and name), so a replay of another map cannot become the line.
2. It checks the route: the ghost must start at the line, reach the finish
   arch (loaded zone 5872), never walk backward, and not jump over a section.
   The world record's shortcut stalls the zone walk at zone 1343 and the
   slower checkpoint route walks backward, so both are rejected here.
3. It checks that the ghost stays inside the 45 m zone-tracking limit and
   that the built line stays right of the final-straight left barrier.
4. It builds the horizontal path replacement: the ghost's x and z at every
   ext5 zone, so the zone numbering (and the finish zone 5872) stay ext5's,
   while the height stays ext5's. That height is the ground reference of the
   final-straight rules: a car above it is safe, a car below it is off-track.
   The built line is validated and installed as maps/A13-Race_0.5m_cl_v5.npy.
5. It copies the ghost into ghosts/ for provenance.

Nothing here starts or stops training. The start sequence is printed at the
end and documented in docs/V5_FINETUNE.md.

Usage:
    python scripts/install_v5_line.py --ghost "C:\\...\\<file>.Replay.Gbx"
    python scripts/install_v5_line.py --ghost <path> --dry-run --report
    python scripts/install_v5_line.py --ghost <path> --force
"""

import argparse
import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import build_ghost_line as bgl  # noqa: E402
import inspect_ghost  # noqa: E402
import prepare_next_lineage as pnl  # noqa: E402
from config_files import config_copy, config_v5_finetune as v5_config  # noqa: E402
from pygbx import Gbx, GbxType  # noqa: E402
from trackmania_rl import map_loader  # noqa: E402

MAP_UID = "K27AW3HYV47qqqXentunIoUERu8"
MAP_NAME = "A13-Race"
BASE_LINE = "A13-Race_0.5m_cl_ext5.npy"
OUT_LINE = "A13-Race_0.5m_cl_v5.npy"
TEMP_LINE = "_v5_install_tmp.npy"
FINISH_ZONE = 5872
AUTHOR_TIME_S = 31.700
RECORD_TIME_S = 32.330
MIN_RACE_TIME_S = 20.0
MAX_RACE_TIME_S = 60.0
MAX_GAP_ZONES = 100
MIN_SPACING_M = 0.25
MAX_SPACING_M = 1.00
MEAN_LINE_ERROR_M = 2.0


@dataclass
class GhostInfo:
    positions: np.ndarray
    lap_time: float
    sample_period: int
    map_uid: str | None
    map_name: str | None
    nickname: str | None
    author_ms: int | None


def first_class(classes, key):
    """pygbx stores some class ids as a list and some as a single object."""
    value = classes.get(key)
    if isinstance(value, list):
        return value[0] if value else None
    return value


def read_ghost(path: Path) -> GhostInfo:
    gbx = Gbx(str(path))
    ghosts = gbx.get_classes_by_ids([GbxType.CTN_GHOST])
    if not ghosts:
        raise SystemExit(f"no ghost inside {path}")
    ghost = min(ghosts, key=lambda g: g.race_time)
    positions = np.array(
        [[r.position.x, r.position.y, r.position.z] for r in ghost.records], dtype=np.float64
    )
    record = first_class(gbx.classes, -1)
    map_uid = map_name = nickname = None
    author_ms = None
    if record is not None:
        nickname = getattr(record, "nickname", None)
        track = getattr(record, "track", None)
        if track is not None:
            challenge = first_class(track.classes, -1)
            map_uid = getattr(challenge, "map_uid", None)
            map_name = getattr(challenge, "map_name", None)
            for value in track.classes.values():
                items = value if isinstance(value, list) else [value]
                for item in items:
                    times = getattr(item, "times", None)
                    if isinstance(times, dict) and "author" in times:
                        author_ms = int(times["author"])
    return GhostInfo(
        positions=positions,
        lap_time=ghost.race_time / 1000.0,
        sample_period=ghost.sample_period,
        map_uid=map_uid,
        map_name=map_name,
        nickname=nickname,
        author_ms=author_ms,
    )


def route_errors(zones, finish_zone: int = FINISH_ZONE, max_gap_zones: int = MAX_GAP_ZONES):
    """The route checks: start, finish, direction and continuity.

    A ghost that stops a few zones before the arch is accepted, because the
    last recorded position can sit just short of the finish line (the WR line
    builder measured 18 m on the best ghost and added one record for it).
    """
    errors = []
    if zones.min() > 30:
        errors.append(f"the ghost starts at zone {zones.min()}, not at the start")
    if zones.max() < finish_zone - 10:
        errors.append(
            f"the ghost reaches only zone {zones.max()}, short of the finish at {finish_zone};"
            " a shortcut or a reversed route cannot be the finetune line"
        )
    backward = int((np.diff(zones) < 0).sum())
    if backward:
        errors.append(f"{backward} backward zone steps; the route must walk forward only")
    gaps = np.diff(zones)
    if gaps.size and int(gaps.max()) > max_gap_zones:
        errors.append(f"a {int(gaps.max())}-zone jump; the ghost skips part of the route")
    return errors


def line_errors(line, base, ghost_position_by_zone, replace_from, replace_to, blend, preamble):
    """The output checks that do not need the file on disk.

    The v5 line follows the ghost's x and z at every ext5 zone; only the
    height stays the base line's. The mapping check therefore looks at both
    horizontal coordinates, and the height check is separate.
    """
    errors = []
    if line.shape != base.shape:
        errors.append(f"the line has shape {line.shape}, the base {base.shape}")
        return errors
    if not np.allclose(line[:, 1], base[:, 1]):
        errors.append("the height changed; it must stay the base line's")
    lo = max(0, replace_from + blend - preamble)
    hi = min(len(line), replace_to - blend - preamble)
    for row in range(lo, hi):
        expected = ghost_position_by_zone[row + preamble]
        if abs(line[row, 0] - expected[0]) > 1e-6:
            errors.append(
                f"row {row} x is {line[row, 0]:.3f} m, the ghost at zone {row + preamble} is"
                f" {expected[0]:.3f} m; the zone-to-row mapping is wrong"
            )
            break
        if abs(line[row, 2] - expected[2]) > 1e-6:
            errors.append(
                f"row {row} z is {line[row, 2]:.3f} m, the ghost at zone {row + preamble} is"
                f" {expected[2]:.3f} m; the zone-to-row mapping is wrong"
            )
            break
    steps = np.linalg.norm(np.diff(line[100:5900], axis=0), axis=1)
    if steps.min() < MIN_SPACING_M:
        errors.append(f"zone spacing falls to {steps.min():.3f} m (minimum {MIN_SPACING_M})")
    if steps.max() > MAX_SPACING_M:
        errors.append(f"zone spacing rises to {steps.max():.3f} m (maximum {MAX_SPACING_M})")
    return errors


def corridor_errors(line, min_zone, left_edge, preamble, last_zone=FINISH_ZONE + 50):
    """The line must stay right of the fixed left barrier of the final straight."""
    first_row = max(0, min_zone - preamble)
    last_row = min(len(line), last_zone - preamble)
    xs = line[first_row:last_row, 0]
    if xs.size and xs.min() < left_edge + 1.0:
        return [
            f"line x {xs.min():.1f} in zones {min_zone}-{last_zone} is at or left of the"
            f" left barrier {left_edge:.1f}"
        ]
    return []


def live_run_name():
    text = (ROOT / "config_files" / "config.py").read_text(encoding="utf-8")
    match = re.search(r'^run_name\s*=\s*"([^"]+)"', text, re.MULTILINE)
    return match.group(1) if match else None


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ghost", type=Path, required=True, help="the reference ghost or replay")
    parser.add_argument("--out", type=str, default=OUT_LINE, help="the file name under maps/")
    parser.add_argument("--base", type=str, default=BASE_LINE)
    parser.add_argument("--replace-from", type=int, default=0, help="first loaded zone to replace")
    parser.add_argument("--replace-to", type=int, default=5900, help="last loaded zone, exclusive")
    parser.add_argument("--blend", type=int, default=200, help="blend length in zones")
    parser.add_argument("--dry-run", action="store_true", help="build and check, install nothing")
    parser.add_argument("--report", action="store_true", help="print the zone comparison table")
    parser.add_argument("--force", action="store_true", help="replace an existing line or a running v5")
    parser.add_argument(
        "--allow-slow",
        action="store_true",
        help=f"accept a ghost slower than the current {RECORD_TIME_S:.3f} s record",
    )
    parser.add_argument("--no-copy-ghost", action="store_true", help="do not copy the ghost to ghosts/")
    parser.add_argument("--overwrite-ghost", action="store_true", help="overwrite a stored ghost")
    return parser.parse_args()


def main():
    args = parse_args()
    ghost = read_ghost(args.ghost)
    errors, warnings = [], []

    print(f"ghost: {args.ghost.name}")
    print(f"map: {ghost.map_name or 'unknown'} ({ghost.map_uid or 'no embedded track header'})")
    print(
        f"race time: {ghost.lap_time:.3f} s, {len(ghost.positions)} records,"
        f" sample period {ghost.sample_period} ms"
    )
    if ghost.author_ms is not None:
        print(f"author medal: {ghost.author_ms / 1000:.3f} s")

    if ghost.map_uid is None:
        warnings.append(
            "the file has no embedded track header; the geometry checks below are the only map gate"
        )
    elif ghost.map_uid != MAP_UID:
        errors.append(f"map UID {ghost.map_uid} is not A13's {MAP_UID}")
    if ghost.map_name and ghost.map_name != MAP_NAME:
        errors.append(f"map name {ghost.map_name!r} is not {MAP_NAME!r}")
    if not MIN_RACE_TIME_S <= ghost.lap_time <= MAX_RACE_TIME_S:
        errors.append(
            f"race time {ghost.lap_time:.3f} s is outside {MIN_RACE_TIME_S:.0f}-{MAX_RACE_TIME_S:.0f} s"
        )
    if ghost.lap_time > RECORD_TIME_S and not args.allow_slow:
        errors.append(
            f"the ghost is {ghost.lap_time:.3f} s, slower than the current record"
            f" {RECORD_TIME_S:.3f} s; pass --allow-slow to accept it anyway"
        )
    elif ghost.lap_time > RECORD_TIME_S:
        warnings.append(
            f"the ghost is {ghost.lap_time:.3f} s, slower than the current record {RECORD_TIME_S:.3f} s"
        )
    if ghost.author_ms is not None and ghost.lap_time * 1000 > ghost.author_ms:
        warnings.append(
            f"the ghost is slower than the author medal ({ghost.author_ms / 1000:.3f} s);"
            " the line can still be tighter than the centreline"
        )

    final = ROOT / "maps" / args.out
    if final.exists() and not args.force:
        errors.append(f"{final.name} already exists; pass --force to replace it")
    live = live_run_name()
    if live == "a13_iqn_v5" and not args.force and pnl.trainer_is_running():
        errors.append("the v5 run is training; stop it with scripts/stop_real_run.ps1 first")

    preamble = bgl.zone_preamble()
    max_vcp = float(config_copy.max_allowable_distance_to_virtual_checkpoint)
    if preamble != int(v5_config.n_zone_centers_extrapolate_before_start_of_map):
        errors.append(
            "the loaded preamble differs from the v5 config; restart training with the v5 config first"
        )
    if max_vcp != float(v5_config.max_allowable_distance_to_virtual_checkpoint):
        errors.append("the zone-tracking limit differs from the v5 config")
    if OUT_LINE not in (ROOT / "config_files" / "config_v5_finetune.py").read_text(encoding="utf-8"):
        warnings.append(f"config_v5_finetune.py does not mention {OUT_LINE}")

    base = np.load(ROOT / "maps" / args.base)
    zone_centers = map_loader.load_next_map_zone_centers(args.base, ROOT)
    zones = bgl.zones_of_positions(ghost.positions, zone_centers)
    gaps = np.diff(zones)
    print(
        f"route: zones {zones.min()} to {zones.max()}, max gap {int(gaps.max())},"
        f" backward {int((gaps < 0).sum())}"
    )
    errors += route_errors(zones)

    offsets = inspect_ghost.lateral_offsets(ghost.positions, zones, zone_centers)
    max_offset = float(np.abs(offsets).max())
    mean_offset = float(np.abs(offsets).mean())
    print(f"lateral from {args.base}: max {max_offset:.1f} m, mean {mean_offset:.1f} m (limit {max_vcp:.1f})")
    if max_offset > max_vcp:
        errors.append(
            f"a record is {max_offset:.1f} m from the base line, past the {max_vcp:.1f} m"
            " zone-tracking limit; the zone walk can stall"
        )
    elif max_offset > 20.0:
        warnings.append(f"a record is {max_offset:.1f} m from the base line")

    ghost_pos_by_zone = bgl.ghost_position_by_zone(zones, ghost.positions, len(zone_centers))
    line = bgl.apply_path_replacement(
        base, ghost_pos_by_zone, args.replace_from, args.replace_to, args.blend, preamble
    )
    errors += line_errors(
        line, base, ghost_pos_by_zone, args.replace_from, args.replace_to, args.blend, preamble
    )

    left_edge = float(v5_config.final_straight_platform_x_center) - float(
        v5_config.final_straight_platform_half_width_m
    )
    errors += corridor_errors(line, int(v5_config.final_straight_min_zone), left_edge, preamble)

    tmp = ROOT / "maps" / TEMP_LINE
    try:
        np.save(tmp, line)
        new_centers = map_loader.load_next_map_zone_centers(TEMP_LINE, ROOT)
        finish_idx = map_loader.find_finish_zone_idx(new_centers, bgl.MAP_PATH)
        steps = np.linalg.norm(np.diff(line[100:5900], axis=0), axis=1)
        print(
            f"built line: {line.shape[0]} rows, finish zone {finish_idx},"
            f" spacing {steps.min():.3f}-{steps.max():.3f} m (mean {steps.mean():.3f})"
        )
        if finish_idx != FINISH_ZONE:
            errors.append(f"the finish zone moved to {finish_idx}, it must stay {FINISH_ZONE}")

        new_zones = bgl.zones_of_positions(ghost.positions, new_centers)
        errors += route_errors(new_zones)
        new_offsets = inspect_ghost.lateral_offsets(ghost.positions, new_zones, new_centers)
        new_mean = float(np.abs(new_offsets).mean())
        print(f"ghost against the built line: mean {new_mean:.2f} m, max {float(np.abs(new_offsets).max()):.2f} m")
        if new_mean > MEAN_LINE_ERROR_M:
            errors.append(
                f"the built line sits {new_mean:.2f} m from the ghost on average;"
                " the lateral mapping is wrong"
            )
        elif new_mean > 1.0:
            warnings.append(f"the built line sits {new_mean:.2f} m from the ghost on average")

        if args.report:
            bgl.report(line, base, ghost.lap_time, tmp)

        if errors:
            print("checks: FAILED")
            for error in errors:
                print(f"  ERROR: {error}")
            for warning in warnings:
                print(f"  WARNING: {warning}")
            return 1
        for warning in warnings:
            print(f"  WARNING: {warning}")
        print("checks: PASS")

        if args.dry_run:
            print("dry run: the line was built and checked, nothing was installed")
            return 0

        os.replace(tmp, final)
        print(f"installed {final}")
        if not args.no_copy_ghost:
            nick = re.sub(r"[^A-Za-z0-9_-]+", "", ghost.nickname or "ghost") or "ghost"
            dest = ROOT / "ghosts" / f"A13-Race_V5_{nick}_{ghost.lap_time:.3f}.Replay.Gbx"
            if dest.exists() and not args.overwrite_ghost:
                print(f"ghost already stored: {dest.name} (use --overwrite-ghost to replace)")
            else:
                shutil.copy2(args.ghost, dest)
                print(f"ghost stored: {dest.name}")
        print("next steps:")
        print("  1. powershell -NoProfile -ExecutionPolicy Bypass -File scripts\\stop_real_run.ps1")
        print("  2. Copy-Item config_files\\config_v5_finetune.py config_files\\config.py")
        print("  3. powershell -NoProfile -ExecutionPolicy Bypass -File scripts\\start_real_run.ps1")
        return 0
    finally:
        if tmp.exists():
            tmp.unlink()


if __name__ == "__main__":
    sys.exit(main())
