"""Plain-assert tests for the finish geometry, no game and no pytest needed.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\test_finish_geometry.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config_files import config_copy
from trackmania_rl import map_loader

ROOT = Path(__file__).resolve().parents[1]
LINE_NAME = "A13-Race_0.5m_cl_ext4.npy"
MAP_PATH = '"A13-Race.Challenge.Gbx"'

# The telemetry module records the finish block center as this point.
FINISH_BLOCK_CENTER = np.array([368.0, 168.0, 304.0])


def _zone_centers():
    return map_loader.load_next_map_zone_centers(LINE_NAME, ROOT)


def test_finish_zone_is_the_arch_not_the_end_of_the_polyline():
    zone_centers = _zone_centers()
    finish_idx = map_loader.find_finish_zone_idx(zone_centers, MAP_PATH)
    # The reference polyline runs 241 m past the arch, so the end of the
    # polyline is not the finish line.
    polyline_end = len(zone_centers) - config_copy.n_zone_centers_extrapolate_after_end_of_map - 1
    assert finish_idx < polyline_end, (finish_idx, polyline_end)
    assert finish_idx == 5872, finish_idx


def test_finish_zone_matches_the_finish_block_position():
    zone_centers = _zone_centers()
    finish_idx = map_loader.find_finish_zone_idx(zone_centers, MAP_PATH)
    line_point = zone_centers[finish_idx]
    distance = float(np.linalg.norm(line_point - FINISH_BLOCK_CENTER))
    assert distance < 4.0, (distance, line_point.tolist())


def test_no_phantom_distance_is_credited_at_the_finish():
    zone_centers = _zone_centers()
    finish_idx = map_loader.find_finish_zone_idx(zone_centers, MAP_PATH)
    (_, _, dist_from_start, _) = map_loader.precalculate_virtual_checkpoints_information(zone_centers)
    credited = dist_from_start[finish_idx]
    assert abs(credited - 2931.6) < 1.0, credited
    # The old code credited the end of the polyline, 241 m further on.
    polyline_end = len(zone_centers) - config_copy.n_zone_centers_extrapolate_after_end_of_map - 1
    phantom = dist_from_start[polyline_end] - credited
    assert abs(phantom - 241.0) < 1.0, phantom


def test_final_zone_cutoff_relaxation_is_reachable():
    zone_centers = _zone_centers()
    finish_idx = map_loader.find_finish_zone_idx(zone_centers, MAP_PATH)
    relaxed_from = finish_idx - 200
    # The car can be at zone 5860 at most (the arch is 5872), so the 5 s
    # relaxation must start before that, or trapped cars never get it.
    assert relaxed_from < 5860, relaxed_from
    assert relaxed_from > 5000, relaxed_from


def test_finish_zone_from_checkpoints_picks_the_highest_index():
    zone_centers = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 2.0],
            [0.0, 0.0, 3.0],
            [0.0, 0.0, 4.0],
        ]
    )
    checkpoints = [np.array([0.0, 0.0, 0.5]), np.array([0.0, 0.0, 3.5])]
    idx = map_loader.finish_zone_idx_from_checkpoints(zone_centers, checkpoints, last_real_zone=4)
    assert idx == 3, idx


def test_finish_zone_from_checkpoints_falls_back_when_no_checkpoint_matches():
    zone_centers = np.array([[0.0, 0.0, float(i)] for i in range(10)])
    checkpoints = [np.array([999.0, 999.0, 999.0])]
    idx = map_loader.finish_zone_idx_from_checkpoints(zone_centers, checkpoints, last_real_zone=9)
    assert idx == 9, idx


def test_finish_zone_uses_the_nearest_real_point_not_the_extrapolated_tail():
    zone_centers = np.array([[0.0, 0.0, float(i)] for i in range(10)])
    checkpoints = [np.array([0.0, 0.0, 2.0]), np.array([0.0, 0.0, 9.0])]
    idx = map_loader.finish_zone_idx_from_checkpoints(zone_centers, checkpoints, last_real_zone=5)
    # The nearest point overall is the extrapolated tail (index 9), but the
    # real point at index 5 is 4 m from the checkpoint and inside the 12 m
    # tolerance. The finish must be the last real point, not the middle
    # checkpoint at index 2.
    assert idx == 5, idx


def test_finish_zone_ignores_a_checkpoint_far_from_every_real_point():
    zone_centers = np.array([[0.0, 0.0, float(i)] for i in range(10)])
    checkpoints = [np.array([0.0, 0.0, 2.0]), np.array([0.0, 0.0, 30.0])]
    idx = map_loader.finish_zone_idx_from_checkpoints(zone_centers, checkpoints, last_real_zone=5)
    assert idx == 2, idx


def test_wr_line_finish_is_the_last_real_zone_not_the_middle_checkpoint():
    line_path = ROOT / "maps" / "A13-Race_0.5m_cl_wr.npy"
    if not line_path.exists():
        print("SKIP test_wr_line_finish_is_the_last_real_zone_not_the_middle_checkpoint")
        return
    zone_centers = map_loader.load_next_map_zone_centers(line_path.name, ROOT)
    finish_idx = map_loader.find_finish_zone_idx(zone_centers, MAP_PATH)
    last_real = len(zone_centers) - config_copy.n_zone_centers_extrapolate_after_end_of_map - 1
    # The line ends about 10 m before the arch. The nearest point to the arch
    # is in the extrapolated tail, so a search over the whole array skips the
    # finish checkpoint and falls back to the middle checkpoint.
    assert last_real - 5 <= finish_idx <= last_real, (finish_idx, last_real)
    distance = float(np.linalg.norm(zone_centers[finish_idx] - FINISH_BLOCK_CENTER))
    assert distance < 12.0, (distance, finish_idx)


def test_wr_finish_checkpoint_binds_to_a_real_zone():
    line_path = ROOT / "maps" / "A13-Race_0.5m_cl_wr.npy"
    if not line_path.exists():
        print("SKIP test_wr_finish_checkpoint_binds_to_a_real_zone")
        return
    zone_centers = map_loader.load_next_map_zone_centers(line_path.name, ROOT)
    next_real, max_real = map_loader.sync_virtual_and_real_checkpoints(zone_centers, MAP_PATH)
    last_real = len(zone_centers) - config_copy.n_zone_centers_extrapolate_after_end_of_map - 1
    real_distances = np.linalg.norm(zone_centers[: last_real + 1] - FINISH_BLOCK_CENTER, axis=1)
    idx = int(real_distances.argmin())
    assert real_distances[idx] < 12.0, real_distances[idx]
    assert max_real[idx] == 12.0, max_real[idx]
    assert np.array_equal(next_real[idx], FINISH_BLOCK_CENTER), next_real[idx]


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
