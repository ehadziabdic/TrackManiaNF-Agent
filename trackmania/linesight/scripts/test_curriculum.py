"""Plain-assert tests for the curriculum rules, no game and no pytest needed.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\test_curriculum.py
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trackmania_rl.tmi_interaction.curriculum import Curriculum


def test_disabled_always_starts_from_line():
    c = Curriculum(enabled=False, spacing_zones=20, max_states=10, start_line_fraction=1.0, min_speed=0.0)
    assert c.note_progress("m", 100, 50.0, "state") is False
    state, zone = c.select("m", "line")
    assert state == "line" and zone is None


def test_final_seeding_not_configured_in_live_recipe():
    # 2026-11-26 audit: final-corner seeding was abandoned. The healthy
    # 19 Nov recipe had no final seeds and still reached 34.240 s with 58%
    # explo finishes, so do not re-enable it as part of a reward fix.
    from config_files import config_copy as config

    assert not hasattr(config, "final_seed_map_substring")
    assert not hasattr(config, "final_seed_start_fraction")


def test_first_state_is_captured_only_past_spacing():
    c = Curriculum(enabled=True, spacing_zones=20, max_states=10, start_line_fraction=0.5, min_speed=5.0)
    assert c.note_progress("m", 100, 50.0, "s100") is True
    assert c.note_progress("m", 110, 50.0, "s110") is False  # inside spacing
    assert c.note_progress("m", 120, 50.0, "s120") is True
    assert c.note_progress("m", 120, 50.0, "s120b") is False  # duplicate
    assert sorted(c.states["m"]) == [100, 120]


def test_slow_states_are_not_captured():
    c = Curriculum(enabled=True, spacing_zones=20, max_states=10, start_line_fraction=0.5, min_speed=10.0)
    assert c.note_progress("m", 100, 4.0, "slow") is False
    assert c.states == {}


def test_faster_state_replaces_slower_one_at_the_same_zone():
    c = Curriculum(enabled=True, spacing_zones=20, max_states=10, start_line_fraction=0.5, min_speed=0.0)
    assert c.note_progress("m", 100, 20.0, "slow") is True
    assert c.note_progress("m", 100, 21.0, "barely_faster") is False
    assert c.note_progress("m", 100, 60.0, "fast") is True
    assert c.states["m"][100] == (60.0, "fast")


def test_first_capture_zone_delays_the_ladder():
    c = Curriculum(
        enabled=True, spacing_zones=20, max_states=10, start_line_fraction=0.5, min_speed=0.0, first_capture_zone=120
    )
    assert c.note_progress("m", 100, 50.0, "too_early") is False
    assert c.note_progress("m", 130, 50.0, "too_early") is False
    assert c.note_progress("m", 140, 50.0, "ok") is True
    assert sorted(c.states["m"]) == [140]


def test_cap_drops_the_lowest_zone():
    c = Curriculum(enabled=True, spacing_zones=20, max_states=3, start_line_fraction=0.5, min_speed=0.0)
    for zone in (100, 120, 140, 160):
        assert c.note_progress("m", zone, 50.0, f"s{zone}") is True
    assert sorted(c.states["m"]) == [120, 140, 160]


def test_selection_uses_only_the_frontier_window():
    c = Curriculum(enabled=True, spacing_zones=20, max_states=100, start_line_fraction=0.0, min_speed=0.0, frontier_window=2)
    for zone in (100, 120, 140, 160, 180):
        c.note_progress("m", zone, 50.0, f"s{zone}")
    picked = {c.select("m", "line", rng=random.Random(seed))[1] for seed in range(200)}
    assert picked <= {160, 180}, picked
    assert picked == {160, 180}


def test_start_line_fraction_is_respected():
    c = Curriculum(enabled=True, spacing_zones=20, max_states=100, start_line_fraction=0.25, min_speed=0.0)
    c.note_progress("m", 100, 50.0, "s100")
    rng = random.Random(1234)
    line = sum(1 for _ in range(4000) if c.select("m", "line", rng=rng)[1] is None)
    assert 800 < line < 1200, line  # 25 percent, generous bounds


def test_line_state_is_returned_when_no_state_exists():
    c = Curriculum(enabled=True, spacing_zones=20, max_states=10, start_line_fraction=0.0, min_speed=0.0)
    assert c.select("m", "line") == ("line", None)


def test_finish_margin_rejects_states_near_the_finish():
    c = Curriculum(
        enabled=True, spacing_zones=20, max_states=10, start_line_fraction=0.5, min_speed=0.0,
        finish_margin_zones=100,
    )
    assert c.note_progress("m", 5700, 50.0, "ok", finish_zone=5826) is True
    assert c.note_progress("m", 5726, 50.0, "too_late", finish_zone=5826) is False
    assert sorted(c.states["m"]) == [5700]


def test_forward_speed_below_minimum_is_rejected():
    c = Curriculum(
        enabled=True, spacing_zones=20, max_states=10, start_line_fraction=0.5, min_speed=0.0,
        min_forward_speed=5.0,
    )
    assert c.note_progress("m", 100, 50.0, "spun", forward_speed=-20.0) is False
    assert c.note_progress("m", 120, 50.0, "sideways", forward_speed=1.0) is False
    assert c.note_progress("m", 140, 50.0, "forward", forward_speed=20.0) is True
    assert sorted(c.states["m"]) == [140]


def test_full_track_ladder_keeps_every_state():
    c = Curriculum(enabled=True, spacing_zones=20, max_states=320, start_line_fraction=0.5, min_speed=0.0)
    for i in range(300):
        assert c.note_progress("m", 100 + i * 20, 50.0, f"s{i}") is True
    assert len(c.states["m"]) == 300
    assert min(c.states["m"]) == 100
    assert max(c.states["m"]) == 100 + 299 * 20


def test_selection_mixes_frontier_and_whole_ladder():
    c = Curriculum(
        enabled=True, spacing_zones=20, max_states=100, start_line_fraction=0.0, min_speed=0.0,
        frontier_window=2, frontier_fraction=0.5,
    )
    for zone in (100, 200, 300, 400, 500):
        c.note_progress("m", zone, 50.0, f"s{zone}")
    rng = random.Random(7)
    picked = [c.select("m", "line", rng=rng)[1] for _ in range(2000)]
    low = sum(1 for z in picked if z <= 300)
    high = sum(1 for z in picked if z >= 400)
    assert low > 200, low
    assert high > 200, high
    assert c.n_frontier_starts > 0 and c.n_uniform_starts > 0


def test_reset_clears_states_but_keeps_counters():
    c = Curriculum(enabled=True, spacing_zones=20, max_states=10, start_line_fraction=0.5, min_speed=0.0)
    c.note_progress("m", 100, 50.0, "s100")
    c.select("m", "line", rng=random.Random(0))
    c.reset()
    assert c.states == {}
    assert c.last_capture_zone == {}
    assert c.n_captured == 1


def test_dense_seeded_spans_do_not_evict_the_whole_track_ladder():
    # Real A13 numbers: 10 m ladder (~292 states) plus two dense 0.5 m spans
    # (~181 and ~251 states). With the old 320 cap every ladder state below
    # the spans was deleted and training saw only the last 430 m.
    c = Curriculum(
        enabled=True, spacing_zones=20, max_states=900, start_line_fraction=0.5, min_speed=0.0,
        seed_map_substring="m", seed_zone_range=(7000, 7180), seed_capture_spacing_zones=1,
        takeoff_seed_map_substring="m", takeoff_seed_zone_range=(7500, 7750),
        takeoff_seed_capture_spacing_zones=1,
    )
    for i in range(300):
        assert c.note_progress("m", 100 + i * 20, 50.0, f"ladder{i}") is True
    for z in range(7000, 7181):
        c.note_progress("m", z, 50.0, f"seed{z}")
    for z in range(7500, 7751):
        c.note_progress("m", z, 50.0, f"takeoff{z}")
    assert min(c.states["m"]) == 100, min(c.states["m"])
    assert len(c.states["m"]) == 300 + 181 + 251


def test_seeded_states_stay_out_of_the_uniform_and_frontier_pools():
    c = Curriculum(
        enabled=True, spacing_zones=20, max_states=900, start_line_fraction=0.0, min_speed=0.0,
        seed_map_substring="m", seed_zone_range=(1000, 1100), seed_capture_spacing_zones=1,
        seed_start_fraction=0.0, frontier_fraction=0.0,
        takeoff_seed_map_substring="m", takeoff_seed_zone_range=(2000, 2100),
        takeoff_seed_capture_spacing_zones=1, takeoff_seed_start_fraction=0.0,
    )
    for z in (100, 200, 300):
        c.note_progress("m", z, 50.0, f"ladder{z}")
    for z in range(1000, 1101):
        c.note_progress("m", z, 50.0, f"seed{z}")
    for z in range(2000, 2101):
        c.note_progress("m", z, 50.0, f"takeoff{z}")
    rng = random.Random(11)
    picked = {c.select("m", "line", rng=rng)[1] for _ in range(500)}
    assert picked == {100, 200, 300}, picked


def test_uniform_falls_back_to_seeded_states_when_the_ladder_is_empty():
    c = Curriculum(
        enabled=True, spacing_zones=20, max_states=50, start_line_fraction=0.0, min_speed=0.0,
        seed_map_substring="m", seed_zone_range=(1000, 1010), seed_capture_spacing_zones=1,
        seed_start_fraction=0.0, frontier_fraction=0.0,
    )
    for z in range(1000, 1011):
        c.note_progress("m", z, 50.0, f"seed{z}")
    picked = {c.select("m", "line", rng=random.Random(3))[1] for _ in range(100)}
    assert picked and picked <= set(range(1000, 1011)), picked


def test_seeded_start_still_uses_only_the_spawn_span():
    c = Curriculum(
        enabled=True, spacing_zones=20, max_states=900, start_line_fraction=0.0, min_speed=0.0,
        seed_map_substring="m", seed_zone_range=(1000, 1100), seed_capture_spacing_zones=1,
        seed_spawn_zone_range=(1000, 1020), seed_start_fraction=1.0, frontier_fraction=0.0,
    )
    for z in (100, 200):
        c.note_progress("m", z, 50.0, f"ladder{z}")
    for z in range(1000, 1101):
        c.note_progress("m", z, 50.0, f"seed{z}")
    rng = random.Random(5)
    picked = {c.select("m", "line", rng=rng)[1] for _ in range(200)}
    assert picked <= set(range(1000, 1021)), picked
    assert len(picked) > 1


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {name}: {exc}")
    print(f"\n{len([n for n in globals() if n.startswith('test_')]) - failures} passed, {failures} failed")
    sys.exit(1 if failures else 0)
