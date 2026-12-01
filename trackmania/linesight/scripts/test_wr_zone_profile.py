"""Plain-assert tests for the WR zone profile, no game and no pytest.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\test_wr_zone_profile.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import prepare_next_lineage as pnl
from config_files import config_copy
from trackmania_rl import map_loader, utilities

LINE_NAME = "A13-Race_0.5m_cl_wr.npy"
MAP_PATH = '"A13-Race.Challenge.Gbx"'
ARCH = np.array([368.0, 168.0, 304.0])

SAMPLE_CONFIG = (
    "run_name = \"a13_iqn_v4\"\n"
    "boost_seed_zone_range = (5550, 5730)\n"
    "curriculum_health_min_zone = 5400\n"
    "final_straight_min_zone = 5450\n"
)


def test_profile_appends_the_measured_values():
    text = pnl.apply_zone_profile(SAMPLE_CONFIG, "wr")
    assert pnl.WR_ZONE_BLOCK_START in text
    assert pnl.WR_ZONE_BLOCK_END in text
    assert "takeoff_seed_zone_range = (3200, 3660)" in text
    assert "boost_seed_zone_range = (4142, 4240)" in text
    assert "curriculum_health_min_zone = 4080" in text
    assert "final_straight_min_zone = 4080" in text


def test_profile_is_idempotent():
    once = pnl.apply_zone_profile(SAMPLE_CONFIG, "wr")
    twice = pnl.apply_zone_profile(once, "wr")
    assert twice.count(pnl.WR_ZONE_BLOCK_START) == 1
    assert twice.count("takeoff_seed_zone_range = (3200, 3660)") == 1
    assert once == twice


def test_profile_none_removes_the_override_and_keeps_the_original():
    with_profile = pnl.apply_zone_profile(SAMPLE_CONFIG, "wr")
    without = pnl.apply_zone_profile(with_profile, "none")
    assert pnl.WR_ZONE_BLOCK_START not in without
    assert "boost_seed_zone_range = (5550, 5730)" in without
    assert "curriculum_health_min_zone = 5400" in without
    assert "final_straight_min_zone = 5450" in without


def test_validation_rejects_a_line_that_ends_before_the_seeds():
    assert pnl.validate_zone_profile(pnl.WR_ZONE_VALUES, 4348) == []
    errors = pnl.validate_zone_profile(pnl.WR_ZONE_VALUES, 4000)
    assert errors, "a finish zone of 4000 should reject the WR profile"
    text = "\n".join(errors)
    assert "boost_seed_zone_range" in text
    assert "curriculum_health_min_zone" in text


def test_wr_line_has_the_expected_finish_and_anchors():
    line_path = ROOT / "maps" / LINE_NAME
    assert line_path.exists(), line_path
    zone_centers = map_loader.load_next_map_zone_centers(LINE_NAME, ROOT)
    finish = map_loader.find_finish_zone_idx(zone_centers, MAP_PATH)
    assert finish == 4348, finish
    assert np.linalg.norm(zone_centers[finish] - ARCH) < 12.0

    # The landing and the final sector are on the final platform, inside the
    # measured x band 356-384.
    for zone in (4080, 4142, 4210, 4240, 4348):
        x = float(zone_centers[zone][0])
        assert 356.0 <= x <= 384.0, (zone, x)
    # The landing is the rightmost point of the final sector, and the final
    # straight is the left part of the platform.
    assert float(zone_centers[4080][0]) > float(zone_centers[4348][0])

    # The line itself must be inside the live final-straight corridor. The
    # corridor follows the line on the right with a 14 m margin and keeps the
    # measured left barrier at x=356.
    for zone in (4080, 4142, 4210, 4240, 4348):
        x = float(zone_centers[zone][0])
        assert not utilities.outside_racing_corridor(
            position_x=x,
            line_x=x,
            center_x=370.0,
            half_width=14.0,
            follows_line=True,
            right_margin=14.0,
        ), (zone, x)

    assert pnl.validate_zone_profile(pnl.WR_ZONE_VALUES, finish) == []


def test_wr_line_is_longer_than_its_finish_zone():
    zone_centers = map_loader.load_next_map_zone_centers(LINE_NAME, ROOT)
    last_real = len(zone_centers) - config_copy.n_zone_centers_extrapolate_after_end_of_map - 1
    assert last_real == 4348, last_real
    assert len(zone_centers) == 5349, len(zone_centers)


if __name__ == "__main__":
    failures = 0
    tests = [name for name in globals() if name.startswith("test_") and callable(globals()[name])]
    for name in sorted(tests):
        try:
            globals()[name]()
            print(f"PASS {name}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL {name}: {exc}")
    print(f"\n{len(tests) - failures} passed, {failures} failed")
    sys.exit(1 if failures else 0)
