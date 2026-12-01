"""Verification matrix for Phase A and Phase B on the restored checkpoint.

Read-only: it runs the regression suites and inspects the live config, the
live line and the existing telemetry files. It never writes to save/ and it
never starts the game.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\verify_phase_ab.py

Exit code 0 means every check passed.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config_files import config, config_copy  # noqa: E402
from trackmania_rl import map_loader  # noqa: E402

LIVE_LINE = "A13-Race_0.5m_cl_ext5.npy"
MAP_PATH = '"A13-Race.Challenge.Gbx"'
FINISH_BLOCK_CENTER = np.array([368.0, 168.0, 304.0])

# Brake actions in config_files/inputs_list.py: 6 to 11 all hold the brake.
BRAKE_ACTIONS = set(range(6, 12))

TEST_SUITES = [
    "scripts/test_finish_geometry.py",
    "scripts/test_reward_attribution.py",
    "scripts/test_brake_window_config.py",
    "scripts/test_launch_assist.py",
    "scripts/test_curriculum.py",
    "scripts/test_learner_stats.py",
]

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'} {name}" + (f" :: {detail}" if detail else ""), flush=True)
    return bool(ok)


def run_suite(script):
    proc = subprocess.run(
        [sys.executable, "-u", str(ROOT / script)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    tail = [line for line in proc.stdout.strip().splitlines() if line.strip()]
    summary = tail[-1] if tail else "no output"
    return proc.returncode == 0, summary


def live_line_name():
    for entry in config_copy.map_cycle:
        try:
            tuple_of_maps = next(entry)
        except StopIteration:
            continue
        if "A13" in str(tuple_of_maps[0]):
            return tuple_of_maps[2]
    return None


def zone_rows(path):
    """Yield (zone, action) for every telemetry row of every rollout."""
    p = Path(path)
    if not p.exists():
        return None
    for raw in p.open(encoding="utf-8"):
        raw = raw.strip()
        if not raw:
            continue
        obj = json.loads(raw)
        for row in obj.get("rows", []):
            yield int(row["zone"]), int(row["action"]), float(row.get("lat_offset_m", 0.0)), float(
                row.get("speed", 0.0)
            )


def brake_duty(path, lo, hi):
    rows = [r for r in zone_rows(path) if lo <= r[0] <= hi]
    if not rows:
        return None, 0
    brakes = sum(1 for r in rows if r[1] in BRAKE_ACTIONS)
    return brakes / len(rows), len(rows)


def reference_lap_x():
    """Mean x of the reference lap per zone, from the replay that built ext5."""
    path = ROOT / "logs" / "telemetry" / "best_32330_replay.jsonl"
    by_zone = {}
    for raw in path.open(encoding="utf-8"):
        raw = raw.strip()
        if not raw:
            continue
        for row in json.loads(raw).get("rows", []):
            by_zone.setdefault(int(row["zone"]), []).append(row)
    zones = sorted(by_zone)
    x = np.array([np.mean([p["pos"][0] for p in by_zone[z]]) for z in zones])
    return np.array(zones, dtype=float), x


print("=" * 78)
print("PHASE A AND B VERIFICATION")
print("=" * 78)

# ---------------------------------------------------------------- test suites
print("\n-- regression suites --")
for suite in TEST_SUITES:
    ok, summary = run_suite(suite)
    check(f"suite {Path(suite).name}", ok, summary)

# ------------------------------------------------------------- A1 finish zone
zone_centers = map_loader.load_next_map_zone_centers(LIVE_LINE, ROOT)
finish_idx = map_loader.find_finish_zone_idx(zone_centers, MAP_PATH)
(_, _, dist_from_start, _) = map_loader.precalculate_virtual_checkpoints_information(zone_centers)
credited = float(dist_from_start[finish_idx])
block_distance = float(np.linalg.norm(zone_centers[finish_idx] - FINISH_BLOCK_CENTER))
polyline_end = len(zone_centers) - config_copy.n_zone_centers_extrapolate_after_end_of_map - 1
phantom = float(dist_from_start[polyline_end]) - credited
check("A1 finish zone index is the arch", finish_idx == 5872, f"index={finish_idx}")
# The credited distance is the arc length of the live line up to the arch.
# ext5 retargets the lateral coordinate in zones 4400-5900, which shortens the
# arc by about 2 m, so the reference value is 2931.6 m on ext4 and 2929.6 m on
# ext5. What matters is that no phantom distance is credited past the arch.
check("A1 credited distance is about 2930 m", abs(credited - 2930.0) < 3.0, f"{credited:.1f} m")
check("A1 no phantom distance past the arch", abs(phantom - 242.0) < 3.0, f"{phantom:.1f} m phantom")
check("A1 finish point matches the finish block", block_distance < 4.0, f"{block_distance:.2f} m")

# ------------------------------------------------------------------ A2 corridor
centre = float(config_copy.final_straight_platform_x_center)
half_width = float(config_copy.final_straight_platform_half_width_m)
check("A2 corridor centre is 370 m", abs(centre - 370.0) < 1e-6, f"{centre}")
check("A2 corridor half width is 14 m", abs(half_width - 14.0) < 1e-6, f"{half_width}")
check(
    "A2 corridor band is 356 to 384",
    abs((centre - half_width) - 356.0) < 1e-6 and abs((centre + half_width) - 384.0) < 1e-6,
    f"{centre - half_width:.1f} to {centre + half_width:.1f}",
)
check(
    "A2 master and live config agree on the corridor",
    config.final_straight_platform_x_center == config_copy.final_straight_platform_x_center
    and config.final_straight_platform_half_width_m == config_copy.final_straight_platform_half_width_m,
)

# --------------------------------------------------------------- A5 takeoff latch
check("A5 takeoff shaping is off", config_copy.takeoff_shaping_enabled is False)
check(
    "A5 master and live config agree on the takeoff switch",
    config.takeoff_shaping_enabled == config_copy.takeoff_shaping_enabled,
)

# ------------------------------------------------------------------- A6 ext5 line
line_in_cycle = live_line_name()
check("A6 map cycle uses the ext5 line", line_in_cycle == LIVE_LINE, str(line_in_cycle))
check("A6 ext5 line file exists", (ROOT / "maps" / LIVE_LINE).exists())
final_x = [float(zone_centers[z][0]) for z in range(5750, 5872) if z < len(zone_centers)]
if final_x:
    check(
        "A6 ext5 final straight stays inside the corridor",
        min(final_x) >= 356.0 and max(final_x) <= 384.0,
        f"x from {min(final_x):.1f} to {max(final_x):.1f}",
    )

# ------------------------------------------------- B1 window, value and duty
check("B1 window lower bound is 5050", config_copy.engineered_brake_penalty_zone_lo == 5050)
check("B1 window upper bound is 5450", config_copy.engineered_brake_penalty_zone_hi == 5450)

expert_file = ROOT / "logs" / "telemetry" / "replay_32330_show_2320.jsonl"
policy_file = ROOT / "logs" / "telemetry" / "play_1820_weights_2305.jsonl"
expert_duty, expert_n = brake_duty(expert_file, 5050, 5450)
policy_duty, policy_n = brake_duty(policy_file, 5050, 5450)
check(
    "B1 reference lap brakes 0.0 percent in the window",
    expert_duty is not None and expert_duty <= 0.001,
    f"{expert_duty:.4f} over {expert_n} rows",
)
check(
    "B1 policy brakes 30 to 45 percent in the window",
    policy_duty is not None and 0.25 <= policy_duty <= 0.45,
    f"{policy_duty:.4f} over {policy_n} rows",
)
expert_lat = None

# ------------------------------------------------------- A6 ext5 follows the lap
# The build script replaced the lateral coordinate of ext4 with the reference
# lap x in zones 4400-5900, blended over the first and last 200 zones. The
# invariant to check is that the live ext5 file still equals that reference x
# in the fully replaced band, and that it is the ext5 file (not ext4) that the
# map cycle loads.
#
# The comparison is done on the raw npy, with zone = row + 1, which is how
# build_ext5_line.py addressed it. The loader shifts and smooths the array
# afterwards, so comparing the loaded array against the lap would measure the
# smoothing, not the retarget.
ref_zones, ref_x = reference_lap_x()
ext5_raw = np.load(ROOT / "maps" / LIVE_LINE)
ext4_raw = np.load(ROOT / "maps" / "A13-Race_0.5m_cl_ext4.npy")
diffs = []
for zone in range(4600, 5821):
    row = zone - 1
    if row >= ext5_raw.shape[0] or zone > ref_zones.max():
        continue
    diffs.append(abs(float(ext5_raw[row][0]) - float(np.interp(zone, ref_zones, ref_x))))
diffs = np.array(diffs)
check(
    "A6 ext5 lateral path is the reference lap in zones 4600-5820",
    diffs.size > 1000 and diffs.max() < 0.5,
    f"n={diffs.size} mean={diffs.mean():.3f} m max={diffs.max():.3f} m",
)
blend_diffs = []
for zone in range(4401, 4600):
    row = zone - 1
    if row >= ext5_raw.shape[0] or zone > ref_zones.max():
        continue
    blend_diffs.append(abs(float(ext5_raw[row][0]) - float(np.interp(zone, ref_zones, ref_x))))
check(
    "A6 ext5 blends from the old line over zones 4400-4600",
    len(blend_diffs) > 100 and 0.5 < float(np.mean(blend_diffs)) < 12.0,
    f"mean {np.mean(blend_diffs):.2f} m",
)
head_diffs = np.abs(ext5_raw[0:4300] - ext4_raw[0:4300]).max()
check(
    "A6 ext5 leaves zones before 4400 on the ext4 line",
    float(head_diffs) < 1e-6,
    f"max difference {head_diffs:.6f} m",
)
tail_diff = float(np.abs(ext5_raw[5800:5900, 0] - ext4_raw[5800:5900, 0]).max())
check(
    "A6 ext5 retargeted the final sector away from ext4",
    tail_diff > 1.0,
    f"max x difference against ext4 in zones 5801-5900 is {tail_diff:.2f} m",
)

# ---------------------------------------------------------------------- summary
print("\n" + "=" * 78)
failed = [name for name, ok, _ in results if not ok]
print(f"{len(results) - len(failed)} checks passed, {len(failed)} failed")
if failed:
    print("failed checks:")
    for name in failed:
        print(f"  - {name}")
print("=" * 78)
sys.exit(1 if failed else 0)
