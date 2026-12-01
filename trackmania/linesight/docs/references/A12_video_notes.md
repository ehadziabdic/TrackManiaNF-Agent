# The A12 video, and what it means for the A13 world record attempt

Source: "2,351,672 Attempts to Beat One World Record | Yosh", 15:26, uploaded
2026-10-26, <https://www.youtube.com/watch?v=nF4FxCTq6-Y>. The transcript is in
`nF4FxCTq6-Y.en.vtt` next to this file.

This is the Linesight author's own experiment on **A12**, a map whose world
record depends on a physics exploit (a "uber bug" that launches the car through
the air to the finish). The AI beat Logica's world record with **10.36 s** after
more than two million attempts. It is the closest published precedent to what
the A13 world record attempt is trying to do.

## What the video actually did

| Time | Technique | Detail |
|---|---|---|
| 01:45 to 02:28 | trial and error alone was not enough | the shortcut took players five years to find and combines two bugs, so the author did not expect the AI to rediscover it unaided |
| 02:38 to 03:13 | **corridor from the top 100 human runs** | every fast run follows a similar setup; the reward is gated on staying inside that corridor, and going outside means **no more rewards**, not death |
| 03:02 to 03:13 | **restart from scratch, practice from points along the corridor** | the agent starts at many points on the approach instead of always at the line |
| 03:57 to 04:12 | **practice the finish separately** | from the start of training it was regularly launched from random points in the finish area, so when the shortcut first worked the end was already learned |
| 06:03 to 06:43 | **random perturbation of the first action on every attempt** | without it, a deterministic game lets the agent memorise its best attempt and repeat it forever; the perturbation forces it to adapt every run |
| 10:46 to 11:26 | **stop learning, keep attempting** | once the technique looked good, the network was frozen so all compute went into attempts per hour |
| 13:33 | the result | 10.36 s, the record, after more than two million attempts and about 200 hours |

## The one assumption to correct

"we have the exact replay ghost from the WR so we do not need much exploration,
exploitation should be very high" is half right.

- **Right:** the ghost removes the need to *discover the route*. The line goes
  through the shortcut, so the reward shaping leads the car there. That is a
  large advantage the A12 team did not have until they collected the top 100
  runs.
- **Wrong:** a ghost stores **positions and event entries, not inputs**. TMNF
  replays have no steering or throttle timeline (the control entries hold
  respawn and checkpoint events only). So the exact bump, the approach angle,
  the speed and the mid-air correction still have to be found by the agent. On
  A12 the flight was the part the AI had to learn, and it took most of the 200
  hours.
- **The trap:** Trackmania is deterministic. A greedy policy with high
  exploitation will lock onto one action sequence and repeat it forever,
  whether or not it works. The video's random first-action perturbation is the
  countermeasure, and we do not have it in the code yet.

The practical shape is the video's: **explore during discovery, exploit after
the shortcut has been seen once.** Not the other way around.

## What our code already has, and what it does not

| Piece | Status |
|---|---|
| a line built from a ghost | `scripts/build_ghost_line.py`, validated end to end |
| a ghost inspector (route direction, deviation, flight, landing) | `scripts/inspect_ghost.py`, added 2026-11-12 |
| curriculum starts along the track | `curriculum_*`, plus seeded ranges |
| seeded practice at the takeoff | `takeoff_seed_zone_range = (4850, 5100)`, 10 percent of rollouts |
| seeded practice at the boost pads | `boost_seed_spawn_zone_range = (5480, 5600)`, 7 percent of rollouts |
| a corridor that terminates | `_off_track_detected`, only at zones 5450 and above, `-6` and the rollout ends |
| a reward gate instead of a kill | **missing**; the video's "outside means no more rewards" is not how our corridor works |
| random perturbation of the first action | **added 2026-11-12**: `first_action_perturbation_probability`, default `0.0` (off), wrapper in `trackmania_rl/policy_wrappers.py`, 6 tests |
| freeze the network and hammer attempts | `PolicyHeadFreeze` exists, currently off |

## Why route A (the flip onto the boost pads) fits our architecture

- It runs **forward** along the track, so a monotone line can represent it.
- The line defines the virtual checkpoints, so if the line follows the shortcut,
  the zone tracker follows the car through the shortcut. The tracker tolerates
  45 m from the next checkpoint (`max_allowable_distance_to_virtual_checkpoint`,
  from `road_width = 90`), which is generous.
- The off-track kill only applies at zone 5450 and above, so **the flight itself
  is not killed**. The landing is the part that has to stay inside the corridor
  or the corridor has to be widened there.

## Why route B (turn at the first checkpoint, drive back, drop off the barrier) is a different problem

If the route turns around and drives back along the track, the zone index
decreases. `game_instance_manager.update_current_zone_idx` only ever increments,
so a line cannot represent a backward route, and "furthest zone" would stop
advancing. `scripts/inspect_ghost.py` reports the number of backward steps and
the biggest backward jump in its first section. Until the ghost is here, route B
is unclassified: if it is forward-only it is trainable like route A, and if it
is backward it needs a different progress model before any training run.

## The gap the shortcut has to close

| Reference | Lap time |
|---|---|
| A13 world record (Axell) | 26.40 s |
| A13 author time | 31.70 s |
| the 32.33 s reference lap the current line is built from | 32.33 s |
| the saved policy | 39.9 s mean, 36.45 s best |

The shortcut has to save about **5.9 s** against the reference lap, which is
consistent with skipping the tube and the descent (zones 4900 to 5450, about
275 m) and landing already at boost-pad speed. It is not a small optimisation;
it is the whole gap.
