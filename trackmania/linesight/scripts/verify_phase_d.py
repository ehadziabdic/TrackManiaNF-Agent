"""Verification matrix for Phase D1 (the racing corridor follows the line).

Read-only: it runs the regression suites and inspects the live config and the
live code. It never writes to save/ and it never starts the game.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\verify_phase_d.py

Exit code 0 means every check passed.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config_files import config, config_copy  # noqa: E402
from trackmania_rl import map_loader, utilities  # noqa: E402

TEST_SUITES = [
    "scripts/test_finish_geometry.py",
    "scripts/test_reward_attribution.py",
    "scripts/test_brake_window_config.py",
    "scripts/test_launch_assist.py",
    "scripts/test_curriculum.py",
    "scripts/test_learner_stats.py",
    "scripts/test_gradient_telemetry.py",
    "scripts/test_policy_head_freeze.py",
    "scripts/test_snapshot_rotator.py",
    "scripts/test_racing_corridor.py",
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


print("=" * 78)
print("PHASE D1 VERIFICATION (racing corridor follows the line)")
print("=" * 78)

print("\n-- regression suites --")
for suite in TEST_SUITES:
    ok, summary = run_suite(suite)
    check(f"suite {Path(suite).name}", ok, summary)

# ------------------------------------------------------------------- the config
check("D1 the corridor follows the line", config_copy.final_straight_corridor_follows_line is True)
check("D1 the right margin is 14 m", config_copy.final_straight_corridor_right_margin_m == 14.0)
check(
    "D1 the left edge is unchanged at 356 m",
    config_copy.final_straight_platform_x_center - config_copy.final_straight_platform_half_width_m == 356.0,
    f"{config_copy.final_straight_platform_x_center} - {config_copy.final_straight_platform_half_width_m}",
)
for key in (
    "final_straight_corridor_follows_line",
    "final_straight_corridor_right_margin_m",
    "final_straight_platform_x_center",
    "final_straight_platform_half_width_m",
):
    check(f"D1 master and live config agree on {key}", getattr(config, key) == getattr(config_copy, key))

# ------------------------------------------------------- the corridor on the line
zone_centers = map_loader.load_next_map_zone_centers("A13-Race_0.5m_cl_ext5.npy", ROOT)
centre = float(config_copy.final_straight_platform_x_center)
half_width = float(config_copy.final_straight_platform_half_width_m)
margin = float(config_copy.final_straight_corridor_right_margin_m)


def outside(x, line_x):
    return utilities.outside_racing_corridor(
        position_x=x,
        line_x=line_x,
        center_x=centre,
        half_width=half_width,
        follows_line=True,
        right_margin=margin,
    )


# The good policy drives at 382.1 in the boost section and the collapsed policy
# landed at 386.9. Both must be inside the corridor now.
boost_line = float(zone_centers[5600 - 1][0])
check(
    "D1 the boost section gives the racing line its margin",
    not outside(382.1, boost_line) and not outside(386.9, boost_line),
    f"line at {boost_line:.1f}, right edge at {boost_line + margin:.1f}",
)
check(
    "D1 a car far off the road in the boost section is still terminated",
    outside(395.5, boost_line),
    f"right edge at {boost_line + margin:.1f}",
)
# The final straight keeps the Phase A protection: the measured left barrier is
# at x 354.1 to 356.5 and the line is at 369.
final_line = float(zone_centers[5850 - 1][0])
check(
    "D1 the left barrier of the final straight is still terminated",
    outside(354.1, final_line) and outside(355.9, final_line),
    f"left edge at {centre - half_width:.1f}",
)
check(
    "D1 the final straight right edge is about 383",
    abs((final_line + margin) - 383.1) < 1.0,
    f"right edge at {final_line + margin:.1f}",
)

# ------------------------------------------------------------------- the code
source = (ROOT / "trackmania_rl/tmi_interaction/game_instance_manager.py").read_text(encoding="utf-8", errors="replace")
check("D1 the rollout uses the shared corridor helper", "outside_racing_corridor(" in source)
check("D1 the rollout reads the config flag", "final_straight_corridor_follows_line" in source)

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
