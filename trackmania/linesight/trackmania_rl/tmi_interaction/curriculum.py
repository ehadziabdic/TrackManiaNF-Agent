"""Multi-start curriculum for long maps.

Every rollout of an untrained agent begins at the start line, so a section the
policy cannot clear is a hard wall: the agent never sees the track beyond it,
the value function never learns it, and the only way past it is a lucky streak
of correct actions that gets exponentially less likely as epsilon drops.

This module keeps simulation states captured along the track and replays a
fraction of the rollouts from those states.  States are captured from the
agent's own rollouts, so the curriculum bootstraps itself: the furthest point
ever reached becomes an increasingly dense ladder of start positions, and the
policy can learn the next section from a state that is already close to it.

Selection mixes two pools.  The frontier pool is the last ``frontier_window``
states, so the policy keeps practising the section it is currently learning.
The uniform pool is the whole ladder, so earlier sections are not forgotten and
the ladder cannot collapse onto the end of a long map.

The object is deliberately free of any TMInterface or numpy dependency so the
selection and capture rules can be tested without launching the game.
"""

from __future__ import annotations

import os
import pickle
import random
from pathlib import Path


class Curriculum:
    """Captures start states along the track and picks one per rollout."""

    def __init__(
        self,
        enabled: bool,
        spacing_zones: int,
        max_states: int,
        start_line_fraction: float,
        min_speed: float,
        frontier_window: int = 12,
        first_capture_zone: int = 0,
        frontier_fraction: float = 1.0,
        min_forward_speed: float | None = None,
        finish_margin_zones: int = 0,
        seed_map_substring: str | None = None,
        seed_zone_range: tuple[int, int] | None = None,
        seed_capture_spacing_zones: int = 1,
        seed_start_fraction: float = 0.0,
        seed_spawn_zone_range: tuple[int, int] | None = None,
        # Second seeded block: the takeoff approach (zones ~4850..5100). Same mechanics.
        takeoff_seed_map_substring: str | None = None,
        takeoff_seed_zone_range: tuple[int, int] | None = None,
        takeoff_seed_capture_spacing_zones: int = 1,
        takeoff_seed_start_fraction: float = 0.0,
        takeoff_seed_spawn_zone_range: tuple[int, int] | None = None,
        # Third seeded block: the last 100 m of the final straight, where the
        # finish bonus is earned and the policy currently stalls.
        final_seed_map_substring: str | None = None,
        final_seed_zone_range: tuple[int, int] | None = None,
        final_seed_capture_spacing_zones: int = 1,
        final_seed_start_fraction: float = 0.0,
        final_seed_spawn_zone_range: tuple[int, int] | None = None,
    ):
        self.enabled = bool(enabled)
        self.spacing_zones = max(1, int(spacing_zones))
        self.max_states = max(1, int(max_states))
        self.start_line_fraction = min(1.0, max(0.0, float(start_line_fraction)))
        self.min_speed = float(min_speed)
        self.frontier_window = max(1, int(frontier_window))
        self.first_capture_zone = max(0, int(first_capture_zone))
        self.frontier_fraction = min(1.0, max(0.0, float(frontier_fraction)))
        self.min_forward_speed = float(min_speed if min_forward_speed is None else min_forward_speed)
        self.finish_margin_zones = max(0, int(finish_margin_zones))
        self.seed_map_substring = seed_map_substring
        self.seed_zone_range = tuple(seed_zone_range) if seed_zone_range else None
        self.seed_capture_spacing_zones = max(1, int(seed_capture_spacing_zones))
        self.seed_start_fraction = min(1.0, max(0.0, float(seed_start_fraction)))
        # Forced starts must not spawn on the pads themselves: the states at the
        # pad indices are mid-launch crash states, and spawning there teaches
        # the policy to avoid the boost instead of riding it. Spawning is kept
        # to the clean approach straight before the pads.
        self.seed_spawn_zone_range = tuple(seed_spawn_zone_range) if seed_spawn_zone_range else None
        self.takeoff_seed_map_substring = takeoff_seed_map_substring
        self.takeoff_seed_zone_range = tuple(takeoff_seed_zone_range) if takeoff_seed_zone_range else None
        self.takeoff_seed_capture_spacing_zones = max(1, int(takeoff_seed_capture_spacing_zones))
        self.takeoff_seed_start_fraction = min(1.0, max(0.0, float(takeoff_seed_start_fraction)))
        self.takeoff_seed_spawn_zone_range = (
            tuple(takeoff_seed_spawn_zone_range) if takeoff_seed_spawn_zone_range else None
        )
        self.final_seed_map_substring = final_seed_map_substring
        self.final_seed_zone_range = tuple(final_seed_zone_range) if final_seed_zone_range else None
        self.final_seed_capture_spacing_zones = max(1, int(final_seed_capture_spacing_zones))
        self.final_seed_start_fraction = min(1.0, max(0.0, float(final_seed_start_fraction)))
        self.final_seed_spawn_zone_range = tuple(final_seed_spawn_zone_range) if final_seed_spawn_zone_range else None

        # map_path -> {zone_idx: (speed, simulation state)}
        self.states: dict[str, dict[int, tuple[float, object]]] = {}
        # map_path -> zone index of the last capture
        self.last_capture_zone: dict[str, int] = {}
        # Optional save target. When set, the ladder is rewritten atomically
        # after each capture so a crash cannot lose the prefix.
        self.persistence_path = None
        # counters for logging
        self.n_captured = 0
        self.n_line_starts = 0
        self.n_state_starts = 0
        self.n_frontier_starts = 0
        self.n_uniform_starts = 0
        self.n_seeded_starts = 0
        self.n_takeoff_seeded_starts = 0
        self.n_final_seeded_starts = 0

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------
    _COUNTERS = (
        "n_captured",
        "n_line_starts",
        "n_state_starts",
        "n_frontier_starts",
        "n_uniform_starts",
        "n_seeded_starts",
        "n_takeoff_seeded_starts",
        "n_final_seeded_starts",
    )

    def to_dict(self):
        """Return the ladder in a pickle-safe, game-free format."""
        maps = {}
        for map_path, per_map in self.states.items():
            maps[map_path] = {
                int(zone): [float(speed), bytes(getattr(state, "data"))]
                for zone, (speed, state) in per_map.items()
            }
        payload = {
            "format": "linesight_curriculum",
            "version": 1,
            "states": maps,
            "last_capture_zone": {map_path: int(zone) for map_path, zone in self.last_capture_zone.items()},
        }
        for name in self._COUNTERS:
            payload[name] = int(getattr(self, name))
        return payload

    def restore_from_dict(self, payload, *, state_factory):
        """Restore a ladder without mutating self until the whole payload is valid."""
        if not isinstance(payload, dict):
            raise ValueError("curriculum payload is not a dictionary")
        if payload.get("format") != "linesight_curriculum":
            raise ValueError("curriculum payload has the wrong format")
        if payload.get("version") != 1:
            raise ValueError(f"curriculum payload has unsupported version {payload.get('version')!r}")
        raw_states = payload.get("states")
        if not isinstance(raw_states, dict):
            raise ValueError("curriculum payload has no states dictionary")

        states = {}
        for map_path, raw_per_map in raw_states.items():
            if not isinstance(map_path, str) or not isinstance(raw_per_map, dict):
                raise ValueError("curriculum payload has an invalid map entry")
            per_map = {}
            for raw_zone, raw_state in raw_per_map.items():
                if not isinstance(raw_zone, int) or isinstance(raw_zone, bool):
                    raise ValueError("curriculum payload has an invalid zone index")
                if not isinstance(raw_state, (list, tuple)) or len(raw_state) != 2:
                    raise ValueError("curriculum payload has an invalid state entry")
                speed, raw = raw_state
                if not isinstance(speed, (int, float)) or not isinstance(raw, (bytes, bytearray)):
                    raise ValueError("curriculum payload has an invalid state value")
                per_map[int(raw_zone)] = (float(speed), state_factory(bytes(raw)))
            states[map_path] = per_map

        restored_last = payload.get("last_capture_zone", {})
        if not isinstance(restored_last, dict):
            raise ValueError("curriculum payload has an invalid last_capture_zone dictionary")
        last = {map_path: int(zone) for map_path, zone in restored_last.items()}
        counters = {}
        for name in self._COUNTERS:
            value = payload.get(name, 0)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"curriculum payload has an invalid counter {name}")
            counters[name] = value

        self.states = states
        self.last_capture_zone = last
        for name, value in counters.items():
            setattr(self, name, value)
        return True

    def save_to_file(self, path) -> None:
        """Write the current ladder atomically: a crash sees the old file or none."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        with tmp.open("wb") as handle:
            pickle.dump(self.to_dict(), handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, target)

    def load_from_file(self, path, *, state_factory) -> bool:
        """Load a persisted ladder if it exists; otherwise keep the current one."""
        source = Path(path)
        if not source.exists():
            return False
        with source.open("rb") as handle:
            payload = pickle.load(handle)
        self.restore_from_dict(payload, state_factory=state_factory)
        return True

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Drop every captured state, keeping the logging counters."""
        self.states.clear()
        self.last_capture_zone.clear()

    # ------------------------------------------------------------------
    # seeded-range capture
    # ------------------------------------------------------------------
    def _seed_zone_span(self, map_path: str):
        substring, zone_range = self.seed_map_substring, self.seed_zone_range
        if not substring or not zone_range:
            return None
        if substring not in str(map_path):
            return None
        lo, hi = zone_range
        if hi <= lo:
            return None
        return int(lo), int(hi)

    def _takeoff_zone_span(self, map_path: str):
        substring, zone_range = self.takeoff_seed_map_substring, self.takeoff_seed_zone_range
        if not substring or not zone_range:
            return None
        if substring not in str(map_path):
            return None
        lo, hi = zone_range
        if hi <= lo:
            return None
        return int(lo), int(hi)

    def _final_zone_span(self, map_path: str):
        substring, zone_range = self.final_seed_map_substring, self.final_seed_zone_range
        if not substring or not zone_range:
            return None
        if substring not in str(map_path):
            return None
        lo, hi = zone_range
        if hi <= lo:
            return None
        return int(lo), int(hi)

    def _final_spawn_zone_span(self, map_path: str):
        substring, zone_range = self.final_seed_map_substring, self.final_seed_spawn_zone_range
        if not substring or not zone_range:
            return None
        if substring not in str(map_path):
            return None
        lo, hi = zone_range
        if hi <= lo:
            return None
        return int(lo), int(hi)

    def _spawn_zone_span(self, map_path: str):
        substring, zone_range = self.seed_map_substring, self.seed_spawn_zone_range
        if not substring or not zone_range:
            return None
        if substring not in str(map_path):
            return None
        lo, hi = zone_range
        if hi <= lo:
            return None
        return int(lo), int(hi)

    def _takeoff_spawn_zone_span(self, map_path: str):
        substring, zone_range = self.takeoff_seed_map_substring, self.takeoff_seed_spawn_zone_range
        if not substring or not zone_range:
            return None
        if substring not in str(map_path):
            return None
        lo, hi = zone_range
        if hi <= lo:
            return None
        return int(lo), int(hi)

    def _in_seeded_span(self, map_path: str, zone_idx: int) -> bool:
        """True when the zone belongs to a densely seeded span.

        Seeded spans have their own rollout budget (``seed_start_fraction`` and
        ``takeoff_seed_start_fraction``).  They must not also enter the general
        frontier/uniform pools: at 0.5 m capture spacing they would otherwise
        outnumber the 10 m ladder and turn most state starts into repeats of
        the same short section.
        """
        seed_span = self._seed_zone_span(map_path)
        if seed_span is not None and seed_span[0] <= zone_idx <= seed_span[1]:
            return True
        takeoff_span = self._takeoff_zone_span(map_path)
        if takeoff_span is not None and takeoff_span[0] <= zone_idx <= takeoff_span[1]:
            return True
        final_span = self._final_zone_span(map_path)
        if final_span is not None and final_span[0] <= zone_idx <= final_span[1]:
            return True
        return False

    # ------------------------------------------------------------------
    # capture
    # ------------------------------------------------------------------
    def note_progress(
        self,
        map_path: str,
        zone_idx: int,
        speed: float,
        state: object,
        forward_speed: float | None = None,
        finish_zone: int | None = None,
    ) -> bool:
        """Store ``state`` if it is a new curriculum point.

        ``speed`` is the magnitude of the car velocity.  ``forward_speed`` is
        its component along the track direction: requiring it to clear the
        minimum rejects a car that is spun around or sliding backwards, which a
        magnitude-only check would accept.  ``finish_zone`` lets the caller
        reject states so close to the finish line that a rollout from them would
        finish almost immediately.

        Returns True when a state was stored, so the caller can log it.
        """
        if not self.enabled:
            return False
        if speed < self.min_speed:
            return False
        if forward_speed is not None and forward_speed < self.min_forward_speed:
            return False
        if finish_zone is not None and zone_idx >= finish_zone - self.finish_margin_zones:
            return False

        seed_span = self._seed_zone_span(map_path)
        takeoff_span = self._takeoff_zone_span(map_path)
        final_span = self._final_zone_span(map_path)

        per_map = self.states.setdefault(map_path, {})
        previous = per_map.get(zone_idx)
        in_seed_span = (
            seed_span is not None
            and seed_span[0] <= zone_idx <= seed_span[1]
            and zone_idx % self.seed_capture_spacing_zones == 0
        )
        in_takeoff_span = (
            takeoff_span is not None
            and takeoff_span[0] <= zone_idx <= takeoff_span[1]
            and zone_idx % self.takeoff_seed_capture_spacing_zones == 0
        )
        in_final_span = (
            final_span is not None
            and final_span[0] <= zone_idx <= final_span[1]
            and zone_idx % self.final_seed_capture_spacing_zones == 0
        )
        in_seed_span = in_seed_span or in_takeoff_span or in_final_span
        if previous is not None:
            # Keep the fastest state seen at this point: a state captured while
            # the car is crawling is a worse starting point than one captured at
            # racing speed, and the ramp can only be climbed with momentum.
            if speed <= previous[0] + 1.0:
                return False
        else:
            last = self.last_capture_zone.get(map_path)
            if last is None:
                last = self.first_capture_zone
            if not in_seed_span and zone_idx < last + self.spacing_zones:
                return False

        per_map[zone_idx] = (speed, state)
        self.last_capture_zone[map_path] = max(zone_idx, self.last_capture_zone.get(map_path, zone_idx))
        self.n_captured += 1

        # Keep a ladder of at most max_states points, dropping the oldest and
        # least useful ones (smallest zone index) once the cap is hit.  With a
        # full-track ladder the cap is sized for the whole map, so this never
        # trims the beginning of the track in normal operation.
        while len(per_map) > self.max_states:
            del per_map[min(per_map)]

        if self.persistence_path is not None:
            try:
                self.save_to_file(self.persistence_path)
            except Exception as exc:
                print(f"curriculum: could not persist to {self.persistence_path}: {type(exc).__name__}: {exc}", flush=True)
        return True

    # ------------------------------------------------------------------
    # selection
    # ------------------------------------------------------------------
    def select(self, map_path: str, line_state: object, rng: random.Random | None = None):
        """Pick the state a rollout starts from.

        Returns ``(state, zone_idx)``.  ``zone_idx`` is None when the rollout
        starts from the start line, which is also what happens while no
        curriculum state exists yet.
        """
        rng = rng or random
        per_map = self.states.get(map_path, {})
        if (not self.enabled) or (not per_map):
            self.n_line_starts += 1
            return line_state, None

        if line_state is None or rng.random() < self.start_line_fraction:
            self.n_line_starts += 1
            return line_state, None

        # Seeded range: a section the policy repeatedly fails on gets a fixed
        # share of all rollouts, so it is trained deliberately instead of being
        # diluted by the frontier/uniform mix. Spawning is restricted to the
        # clean approach windows; states on the pads themselves are doomed
        # mid-launch states and would teach the policy to avoid the boost.
        spawn_t_span = self._takeoff_spawn_zone_span(map_path)
        if spawn_t_span is not None and self.takeoff_seed_start_fraction > 0 and rng.random() < self.takeoff_seed_start_fraction:
            seeded = [z for z in per_map if spawn_t_span[0] <= z <= spawn_t_span[1]]
            if seeded:
                zone_idx = rng.choice(seeded)
                self.n_takeoff_seeded_starts += 1
                self.n_seeded_starts += 1
                self.n_state_starts += 1
                return per_map[zone_idx][1], zone_idx

        spawn_span = self._spawn_zone_span(map_path)
        if spawn_span is not None and self.seed_start_fraction > 0 and rng.random() < self.seed_start_fraction:
            seeded = [z for z in per_map if spawn_span[0] <= z <= spawn_span[1]]
            if seeded:
                zone_idx = rng.choice(seeded)
                self.n_seeded_starts += 1
                self.n_state_starts += 1
                return per_map[zone_idx][1], zone_idx

        spawn_final_span = self._final_spawn_zone_span(map_path)
        if (
            spawn_final_span is not None
            and self.final_seed_start_fraction > 0
            and rng.random() < self.final_seed_start_fraction
        ):
            seeded = [z for z in per_map if spawn_final_span[0] <= z <= spawn_final_span[1]]
            if seeded:
                zone_idx = rng.choice(seeded)
                self.n_final_seeded_starts += 1
                self.n_seeded_starts += 1
                self.n_state_starts += 1
                return per_map[zone_idx][1], zone_idx

        zones = sorted(per_map)
        # Keep the densely seeded spans out of the general pools; they have
        # their own start budgets above. Fall back to everything if the ladder
        # itself is still empty.
        ladder = [z for z in zones if not self._in_seeded_span(map_path, z)]
        pool_source = ladder or zones
        if rng.random() < self.frontier_fraction:
            pool = pool_source[-self.frontier_window :]
            self.n_frontier_starts += 1
        else:
            pool = pool_source
            self.n_uniform_starts += 1
        zone_idx = rng.choice(pool)
        self.n_state_starts += 1
        return per_map[zone_idx][1], zone_idx

    # ------------------------------------------------------------------
    # reporting
    # ------------------------------------------------------------------
    def summary(self, map_path: str) -> str:
        per_map = self.states.get(map_path, {})
        if not per_map:
            return "curriculum: no states yet"
        zones = sorted(per_map)
        return (
            f"curriculum: {len(zones)} states, "
            f"{max(0, zones[0] - 20) * 0.5:.0f} m to {max(0, zones[-1] - 20) * 0.5:.0f} m, "
            f"line starts {self.n_line_starts}, state starts {self.n_state_starts} "
            f"(frontier {self.n_frontier_starts}, uniform {self.n_uniform_starts}, "
            f"seeded {self.n_seeded_starts} [takeoff {self.n_takeoff_seeded_starts}, "
            f"final {self.n_final_seeded_starts}])"
        )
