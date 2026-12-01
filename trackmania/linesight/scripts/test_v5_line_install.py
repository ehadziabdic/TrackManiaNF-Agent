"""Plain-assert tests for the v5 line installer, no game and no pytest.

The things pinned here are the ones that would silently poison a multi-day
run: the zone-to-row mapping (the loaded line has a 20-row preamble), the
route gate (a shortcut or a reversed route must be refused), the path
replacement (x and z follow the ghost, height stays the base line), and the
dormant v5 config (from-scratch recipe, 500k buffer, the v5 line).

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\test_v5_line_install.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import build_ghost_line as bgl
import install_v5_line as ivl

PREAMBLE = 20


def test_zone_to_row_mapping_uses_the_preamble():
    line = np.zeros((10, 3), dtype=np.float64)
    line[:, 1] = 5.0
    line[:, 2] = np.arange(10)
    ghost_x = np.arange(60, dtype=np.float64)
    out = bgl.apply_lateral_replacement(line, ghost_x, 20, 30, 0, PREAMBLE)
    for row in range(10):
        assert abs(out[row, 0] - (row + PREAMBLE)) < 1e-9, (row, out[row, 0])
        assert out[row, 1] == 5.0
        assert out[row, 2] == row


def test_blend_starts_at_zero_and_reaches_one():
    line = np.zeros((30, 3), dtype=np.float64)
    line[:, 2] = np.arange(30) * 0.5
    ghost_x = np.full(60, 10.0)
    out = bgl.apply_lateral_replacement(line, ghost_x, 20, 40, 5, PREAMBLE)
    assert out[0, 0] == 0.0, "zone 20 is the edge, weight must be 0"
    assert abs(out[5, 0] - 10.0) < 1e-9, "zone 25 is inside, weight must be 1"
    assert abs(out[19, 0] - 2.0) < 1e-9, "zone 39 is one zone from the edge, weight 1/5"


def test_route_gate_accepts_the_normal_route():
    zones = np.arange(19, 6360)
    assert ivl.route_errors(zones) == []


def test_route_gate_accepts_a_ghost_that_stops_at_the_arch():
    zones = np.arange(19, 5868)
    assert ivl.route_errors(zones) == [], "the last record may sit a few zones before the arch"


def test_route_gate_rejects_a_shortcut():
    zones = np.arange(19, 1344)
    errors = ivl.route_errors(zones)
    assert any("short of the finish" in error for error in errors), errors


def test_route_gate_rejects_a_reversed_route():
    zones = np.arange(19, 6360)
    zones[100] = zones[99] - 1
    errors = ivl.route_errors(zones)
    assert any("backward" in error for error in errors), errors


def test_route_gate_rejects_a_jump():
    zones = np.arange(19, 6360)
    zones[200:] += 200
    errors = ivl.route_errors(zones)
    assert any("jump" in error for error in errors), errors


def test_ghost_position_by_zone_interpolates_and_clamps():
    zones = np.array([10, 20, 20, 30])
    positions = np.array(
        [[0.0, 1.0, 0.0], [10.0, 2.0, 1.0], [99.0, 9.0, 99.0], [20.0, 3.0, 2.0]]
    )
    out = bgl.ghost_position_by_zone(zones, positions, 40)
    assert np.allclose(out[0], positions[0]), "before the first record clamps"
    assert np.allclose(out[10], positions[0])
    assert np.allclose(out[20], positions[1]), "the first record at a repeated zone wins"
    assert np.allclose(out[25], 0.5 * (positions[1] + positions[3]))
    assert np.allclose(out[39], positions[3]), "after the last record clamps"


def test_path_replacement_follows_x_and_z_and_keeps_height():
    line = np.zeros((30, 3), dtype=np.float64)
    line[:, 1] = 5.0
    line[:, 2] = np.arange(30) * 0.5
    pos = np.zeros((60, 3), dtype=np.float64)
    pos[:, 0] = 10.0
    pos[:, 1] = -100.0  # must be ignored: the height stays the base line's
    pos[:, 2] = np.arange(60) * 0.5 + 3.0
    out = bgl.apply_path_replacement(line, pos, 20, 40, 5, PREAMBLE)
    assert out[0, 0] == 0.0, "zone 20 is the edge, weight must be 0"
    assert abs(out[5, 0] - 10.0) < 1e-9, "zone 25 is inside, weight must be 1"
    assert abs(out[5, 2] - pos[25, 2]) < 1e-9, "the ghost's z is copied"
    assert np.allclose(out[:, 1], 5.0), "height must not change"


def test_line_gate_rejects_a_moved_height():
    line = np.zeros((6339, 3), dtype=np.float64)
    base = line.copy()
    line[5, 1] = 1.0
    errors = ivl.line_errors(line, base, np.zeros((7400, 3)), 0, 5900, 200, PREAMBLE)
    assert any("height" in error for error in errors), errors


def test_line_gate_rejects_a_moved_along_track_coordinate():
    base = np.zeros((6339, 3), dtype=np.float64)
    base[:, 2] = np.arange(6339) * 0.5
    line = base.copy()
    ghost_pos = np.zeros((7400, 3), dtype=np.float64)
    ghost_pos[:, 2] = (np.arange(7400) - PREAMBLE) * 0.5
    line[300, 2] += 1.0
    errors = ivl.line_errors(line, base, ghost_pos, 0, 5900, 200, PREAMBLE)
    assert any("zone-to-row" in error for error in errors), errors


def test_line_gate_accepts_a_clean_line():
    base = np.zeros((6339, 3), dtype=np.float64)
    base[:, 2] = np.arange(6339) * 0.5
    line = base.copy()
    ghost_pos = np.zeros((7400, 3), dtype=np.float64)
    ghost_pos[:, 2] = (np.arange(7400) - PREAMBLE) * 0.5
    assert ivl.line_errors(line, base, ghost_pos, 0, 5900, 200, PREAMBLE) == []


def test_corridor_gate_rejects_left_of_the_barrier():
    line = np.zeros((6339, 3), dtype=np.float64)
    line[:, 0] = 370.0
    assert ivl.corridor_errors(line, 5450, 356.0, PREAMBLE) == []
    line[5500, 0] = 350.0
    errors = ivl.corridor_errors(line, 5450, 356.0, PREAMBLE)
    assert errors and "barrier" in errors[0], errors


def test_v5_config_is_the_from_scratch_recipe():
    text = (ROOT / "config_files" / "config_v5_finetune.py").read_text(encoding="utf-8")
    assert 'run_name = "a13_iqn_v5"' in text
    assert text.count('"A13-Race_0.5m_cl_v5.npy"') == 2, "the 4x and the 1x map entries"
    assert "first_action_perturbation_probability = 1.0" in text
    assert "(7_000_000 * global_schedule_speed, (500000, 250000))" in text
    assert "WR zone profile" not in text
    assert "show_record_ghost" not in text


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
