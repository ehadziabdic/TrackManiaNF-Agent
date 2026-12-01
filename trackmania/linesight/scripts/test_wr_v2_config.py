"""Plain-assert tests for the WR v2 config (ALT shortcut line), no game, no pytest.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\test_wr_v2_config.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import prepare_next_lineage as pnl
from config_files import config_wr_v2 as config
from trackmania_rl import map_loader

LINE_NAME = "A13-Race_0.5m_cl_wr2.npy"
MAP_PATH = '"A13-Race.Challenge.Gbx"'
FINISH_ZONE = 2493
TRAIN_REPEATS = 4
EVAL_REPEATS = 1


def test_run_identity_is_a_new_lineage():
    assert config.run_name == "a13_iqn_wr_v2"
    other_runs = {"a13_iqn_v1", "a13_iqn_v2", "a13_iqn_v4", "a13_iqn_wr", "a13_iqn_v5"}
    assert config.run_name not in other_runs


def test_map_cycle_points_only_at_the_alt_line():
    entries = []
    for group in config.map_cycle:
        entries.extend(list(group))
    a13 = [entry for entry in entries if entry[0] == "A13"]
    assert len(a13) == TRAIN_REPEATS + EVAL_REPEATS, len(a13)
    assert all(entry[1] == MAP_PATH for entry in a13)
    assert all(entry[2] == LINE_NAME for entry in a13)
    assert sum(1 for entry in a13 if entry[3]) == TRAIN_REPEATS
    assert sum(1 for entry in a13 if not entry[3]) == EVAL_REPEATS
    assert (ROOT / "maps" / LINE_NAME).is_file()


def test_alt_line_is_the_measured_ghost_line():
    line = np.load(ROOT / "maps" / LINE_NAME)
    assert line.shape == (2474, 3), line.shape
    assert not np.isnan(line).any()
    steps = np.linalg.norm(np.diff(line, axis=0), axis=1)
    assert 0.45 <= float(steps.min()) and float(steps.max()) <= 0.55, (steps.min(), steps.max())
    zone_centers = map_loader.load_next_map_zone_centers(LINE_NAME, ROOT)
    finish = map_loader.find_finish_zone_idx(zone_centers, MAP_PATH)
    assert finish == FINISH_ZONE, finish


def test_zone_profile_fits_the_alt_line():
    values = {
        name: getattr(config, name)
        for name in (
            "takeoff_seed_zone_range",
            "takeoff_seed_spawn_zone_range",
            "boost_seed_zone_range",
            "boost_seed_spawn_zone_range",
            "curriculum_health_min_zone",
            "final_straight_min_zone",
        )
    }
    assert pnl.validate_zone_profile(values, finish_zone=FINISH_ZONE) == []


def test_forced_starts_sit_before_the_brake_and_the_pads():
    # Measured on the 28.080 s ghost: the upper-platform brake starts at zone
    # ~1,958 and the first turbo pad acceleration is at zone ~2,208. A forced
    # start after those points teaches braking or a pad launch from a state the
    # real run never has.
    assert config.takeoff_seed_spawn_zone_range == (1820, 1955)
    assert config.boost_seed_spawn_zone_range == (2150, 2195)
    assert config.takeoff_seed_spawn_zone_range[1] <= 1958
    assert config.boost_seed_spawn_zone_range[1] <= 2200


def test_takeoff_span_stops_at_the_lip():
    # Seeded zones are excluded from the frontier/uniform pools, so a span that
    # reaches the touchdown would capture states it can never spawn from. The
    # fall and the landing stay in the general ladder instead.
    assert config.takeoff_seed_zone_range == (1820, 2020)
    assert config.takeoff_seed_zone_range[1] < 2114


def test_final_sector_gates_start_at_the_landing():
    assert config.curriculum_health_min_zone == 2114
    assert config.final_straight_min_zone == 2114
    assert config.final_straight_off_platform_enabled is True
    assert config.final_straight_corridor_follows_line is True


def test_windows_beyond_the_alt_finish_stay_inert():
    assert config.engineered_brake_penalty_zone_lo > FINISH_ZONE
    assert config.engineered_brake_penalty_zone_hi > FINISH_ZONE
    assert config.takeoff_shaping_enabled is False
    assert config.engineered_airborne_reward_schedule == [(0, 0.0)]
    assert config.engineered_grounded_reward_schedule == [(0, 0.0)]


def test_recipe_matches_wr_v2_best_evidence():
    # The only deliberate divergence from the old WR v1 proxy is the first
    # action perturbation, based on the v4 history and the absent from-line lap.
    assert config.first_action_perturbation_probability == 0.0
    assert config.memory_size_schedule[-1][1] == (500000, 250000)
    assert config.takeoff_seed_start_fraction == 0.10
    assert config.boost_seed_start_fraction == 0.07


def test_first_action_perturbation_is_off_for_line_starts():
    # v4, run from the same from-scratch recipe on the adjacent route, set this
    # to 0.0 and reached finished laps; WR v1 and WR v2 both used 1.0 and never
    # produced a from-line finish. The uniform 1/12 action lottery also gives
    # only the exact straight-ahead action every twelfth attempt.
    assert config.first_action_perturbation_probability == 0.0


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
