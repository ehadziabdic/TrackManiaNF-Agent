"""Plain-assert tests for curriculum persistence.

WR v2's checkpoints contain weights and optimizer state but not the curriculum
ladder, so every resume rebuilt the prefix from scratch and could never finish
from the line. These tests pin the persistence format without importing the
game: a state is only required to carry raw bytes and a race time.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from trackmania_rl.tmi_interaction.curriculum import Curriculum

MAP = '"A13-Race.Challenge.Gbx"'


class FakeState:
    def __init__(self, data, race_time=0.0):
        self.data = bytearray(data)
        self.race_time = race_time

    def __eq__(self, other):
        return bytes(self.data) == bytes(other.data)


def state_factory(raw):
    return FakeState(bytes(raw), race_time=float(len(raw)))


def curriculum_with_two_states():
    c = Curriculum(True, 20, 10, 0.0, 5.0)
    c.states[MAP] = {
        100: (30.0, FakeState(b"a" * 37, 12.5)),
        1200: (88.0, FakeState(b"b" * 123, 240.0)),
    }
    c.last_capture_zone[MAP] = 1200
    c.n_captured = 2
    c.n_line_starts = 3
    c.n_state_starts = 4
    c.n_frontier_starts = 1
    c.n_uniform_starts = 2
    c.n_seeded_starts = 3
    c.n_takeoff_seeded_starts = 1
    return c


def test_round_trip_preserves_zones_speeds_bytes_and_counters():
    source = curriculum_with_two_states()
    restored_state = source.to_dict()
    target = Curriculum(True, 20, 10, 0.0, 5.0)
    target.restore_from_dict(restored_state, state_factory=state_factory)
    assert list(target.states[MAP]) == [100, 1200]
    assert target.states[MAP][100][0] == 30.0
    assert target.states[MAP][1200][0] == 88.0
    assert bytes(target.states[MAP][100][1].data) == b"a" * 37
    assert target.states[MAP][1200][1].race_time == 123.0
    assert target.last_capture_zone[MAP] == 1200
    assert target.n_captured == 2
    assert target.n_line_starts == 3
    assert target.n_state_starts == 4
    assert target.n_frontier_starts == 1
    assert target.n_uniform_starts == 2
    assert target.n_seeded_starts == 3
    assert target.n_takeoff_seeded_starts == 1


def test_file_round_trip_is_atomic_and_loadable(tmp_path=None):
    source = curriculum_with_two_states()
    target_path = ROOT / "logs" / "_test_curriculum_state.pkl"
    target_path.unlink(missing_ok=True)
    source.save_to_file(target_path)
    assert not target_path.with_suffix(target_path.suffix + ".tmp").exists()
    target = Curriculum(True, 20, 10, 0.0, 5.0)
    target.load_from_file(target_path, state_factory=state_factory)
    assert target.states == source.states
    target_path.unlink()


def test_missing_file_is_a_noop():
    target = Curriculum(True, 20, 10, 0.0, 5.0)
    target.load_from_file(ROOT / "logs" / "_curriculum_state_that_does_not_exist.pkl", state_factory=state_factory)
    assert target.states == {}


def test_corrupt_file_does_not_replace_an_existing_ladder():
    source = curriculum_with_two_states()
    target = Curriculum(True, 20, 10, 0.0, 5.0)
    target.restore_from_dict(source.to_dict(), state_factory=state_factory)
    before = dict(target.states[MAP])
    target_path = ROOT / "logs" / "_test_corrupt_curriculum.pkl"
    target_path.write_bytes(b"not a pickle")
    try:
        target.load_from_file(target_path, state_factory=state_factory)
    except Exception:
        pass
    assert target.states[MAP] == before
    target_path.unlink()


if __name__ == "__main__":
    failures = 0
    tests = [name for name in globals() if name.startswith("test_") and callable(globals()[name])]
    for name in sorted(tests):
        try:
            globals()[name]()
            print(f"PASS {name}")
        except Exception as exc:
            failures += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failures} passed, {failures} failed")
    sys.exit(1 if failures else 0)
