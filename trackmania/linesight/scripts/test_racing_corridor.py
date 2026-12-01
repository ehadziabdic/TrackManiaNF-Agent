"""Plain-assert tests for the final-sector racing corridor.

Why this exists: the off-track rule used a fixed box around x = 370 (356 to
384). The ext5 racing line peaks at x 381.3 in the boost section, only 2.7 m
from that edge, and the good policy already drives at 382.1. So a tracking
error of a few metres, which the reward barely prices, turned into a dead
rollout with a -6.0 penalty and no finish bonus. Both collapses of
2026-11-11 and 2026-11-12 ended in exactly that band.

The corridor now follows the racing line on the right side, and keeps the
physical left barrier as a fixed edge.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\test_racing_corridor.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trackmania_rl.utilities import outside_racing_corridor

# The live values: the left wall of the final straight was measured at
# x 354.1 to 356.5, so the left edge stays at 370 - 14 = 356.
CENTER = 370.0
HALF_WIDTH = 14.0
RIGHT_MARGIN = 14.0


def test_fixed_box_behaviour_is_unchanged_when_the_line_is_not_followed():
    assert outside_racing_corridor(356.0, 370.0, CENTER, HALF_WIDTH, follows_line=False) is False
    assert outside_racing_corridor(355.9, 370.0, CENTER, HALF_WIDTH, follows_line=False) is True
    assert outside_racing_corridor(384.0, 370.0, CENTER, HALF_WIDTH, follows_line=False) is False
    assert outside_racing_corridor(384.1, 370.0, CENTER, HALF_WIDTH, follows_line=False) is True


def test_the_left_edge_stays_at_the_physical_left_barrier():
    # The line is at 369 on the final straight, the wall contact was measured
    # at x 354.1 to 356.5, so the left edge must stay at 356.
    assert outside_racing_corridor(356.0, 369.0, CENTER, HALF_WIDTH, follows_line=True, right_margin=RIGHT_MARGIN) is False
    assert outside_racing_corridor(355.9, 369.0, CENTER, HALF_WIDTH, follows_line=True, right_margin=RIGHT_MARGIN) is True


def test_the_right_edge_follows_the_racing_line():
    # On the final straight the line is at 369, so the right edge is 383.
    assert outside_racing_corridor(383.0, 369.0, CENTER, HALF_WIDTH, follows_line=True, right_margin=RIGHT_MARGIN) is False
    assert outside_racing_corridor(383.1, 369.0, CENTER, HALF_WIDTH, follows_line=True, right_margin=RIGHT_MARGIN) is True


def test_the_boost_section_gains_the_margin_the_line_needs():
    # The ext5 line peaks at x 381.3 in the boost section. The good policy
    # drives at 382.1 and the collapsed policy landed at 386.9.
    line_x = 381.3
    assert outside_racing_corridor(382.1, line_x, CENTER, HALF_WIDTH, follows_line=True, right_margin=RIGHT_MARGIN) is False
    assert outside_racing_corridor(386.9, line_x, CENTER, HALF_WIDTH, follows_line=True, right_margin=RIGHT_MARGIN) is False
    assert outside_racing_corridor(395.2, line_x, CENTER, HALF_WIDTH, follows_line=True, right_margin=RIGHT_MARGIN) is False
    assert outside_racing_corridor(395.4, line_x, CENTER, HALF_WIDTH, follows_line=True, right_margin=RIGHT_MARGIN) is True


def test_the_right_margin_defaults_to_the_half_width():
    assert outside_racing_corridor(383.0, 369.0, CENTER, HALF_WIDTH, follows_line=True) is False
    assert outside_racing_corridor(383.1, 369.0, CENTER, HALF_WIDTH, follows_line=True) is True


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
