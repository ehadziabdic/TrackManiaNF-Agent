# A13-Race course deliverable: what is where

Everything needed to read, run and reproduce this project. The full write-up
with the measurements is in `.wagent/docs/plans/a13-project-report.md` (the
project repository is one level up, at `Trackmania/linesight`).

## The result

| | |
|---|---|
| The saved policy | `save/a13_iqn_v2`, the 18:20 checkpoint of the v2 lineage |
| Its measured quality | 18 to 20 of 20 greedy line-start rollouts finish, lap times 36.5 to 43.2 s, mean 39.9 s |
| The best lap this project drove | 32.330 s, replayable from `save/a13_iqn_v2/best_runs/A13_32_330` |
| The reference times | author 31.70 s, gold 33.79 s, world record 26.40 s |

The saved policy is also backed up untouched at
`save/a13_iqn_v2_backup_20261111_1820_final`, and as a golden snapshot at
`save/_snapshots/a13_iqn_v2/20261112_022704`.

## The files that matter

| Path | What it is |
|---|---|
| `docs/figures/a13-telemetry-comparison.png` | the figure: what the reference lap, the saved policy and the collapsed policy do on the same map, band by band |
| `logs/video/a13_record_32_330.mp4` | the end to end demonstration: the agent driving the 32.330 s lap in TrackMania itself, windowed, 70 s of desktop recording |
| `scripts/make_figures.py` | rebuilds that figure (hand written SVG, because matplotlib rasterises with a native extension that crashes on this machine) |
| `scripts/inspect_ghost.py` | reads a ghost or replay before it becomes a line: route direction, distance from the line, corridor, flight and landing |
| `scripts/build_ghost_line.py` | turns a replay into a line, validated on the user's own 39.93 s lap; the zone-to-row mapping accounts for the loaded line's 20-row preamble |
| `scripts/install_v5_line.py` | the v5 finetune gate: checks the map, route, tracking limit and final corridor, then builds and installs `maps/A13-Race_0.5m_cl_v5.npy` |
| `docs/V5_FINETUNE.md` | the v5 runbook: the ghost gates, the install, the start sequence and what to watch |
| `ghosts/README.md` | where the downloaded ghost files go and how they are named |
| `scripts/record_demo.py` | rebuilds that video (replays the agent's inputs through the plugin into the game and captures the screen with ffmpeg) |
| `scripts/telemetry_driver.py` | the 20-rollout greedy measurement. `--checkpoint a13_iqn_v2` picks the lineage to measure |
| `scripts/canary_watch.py` | the live watch: the finish rate, the lap times, the learning rate and the gradient numbers, with a gate verdict |
| `scripts/watch_from_scratch.py` | the same for the from-scratch lineage, with the curriculum progress |
| `scripts/snapshot_rotator.py` | keeps a rolling history of the checkpoint, one every 15 minutes, 24 kept |
| `scripts/verify_phase_ab.py`, `verify_phase_c.py`, `verify_phase_d.py` | the repeatable verification matrix of each phase; they assert the v4/ext5 configuration, so after the v5 prepare they report three expected failures |
| `scripts/test_*.py` | 131 tests in 19 suites, plain asserts, no pytest needed (the report records 87 in 12 at the time of the record; the new suites cover the WR line, the zone profile, the preparation guard, the action dtype and the v5 installer) |
| `save/a13_iqn_v2_*_collapsed_*` | the four collapsed policies, kept as evidence |
| `save/_snapshots/` | the checkpoint history |

## Reproducing the measurement

```powershell
cd C:\Users\eminha\Documents\Projects\RL\Trackmania\linesight
C:\Users\eminha\miniconda3\envs\linesight\python.exe -u scripts\telemetry_driver.py `
  --rollouts 20 --port 8480 --out logs\telemetry\check.jsonl --line-starts-only `
  --checkpoint a13_iqn_v2
```

## Replaying the 32.330 s lap on screen

```powershell
C:\Users\eminha\miniconda3\envs\linesight\python.exe -u scripts\telemetry_driver.py `
  --replay save\a13_iqn_v2\best_runs\A13_32_330\A13_32_330.inputs `
  --rollouts 1 --port 8480 --out logs\telemetry\replay.jsonl --line-starts-only
```

## The lineages

| Lineage | Folder | State |
|---|---|---|
| v2 | `save/a13_iqn_v2` | the deliverable. The verified 18:20 policy |
| v4 | `save/a13_iqn_v4` | the from-scratch run under the current code, started 2026-11-12 10:07, paused |
| v5 | `save/a13_iqn_v5` | the finetune, prepared 2026-11-14, waiting for the user's reference ghost |
| wr | `save/a13_iqn_wr` | the WR-shortcut experiment, started as v5 on 2026-11-12 21:46 and renamed on 2026-11-14 |

`config_files/config.py` holds `run_name`, which decides which lineage the
training writes to. It is `a13_iqn_wr` at the moment; the dormant finetune
config is `config_files/config_v5_finetune.py`, and `save/a13_iqn_v2` remains
the deliverable. Set it back to `a13_iqn_v2` to resume the deliverable lineage.

## The open problem, in one paragraph

Continuing to train the good policy destroyed it three times in a row
(2026-11-11 and 2026-11-12), and the learning rate, the corridor and the
price on failure each changed how long it took without changing the outcome.
The chain is measured: the learner removes the braking in the descent and in
the boost section, the car flies them, it lands 5 to 15 m to the right of the
racing line, and the reward pays nothing for that because the distance reward
runs along the centerline and the checkpoint shaping is a potential difference.
The from-scratch run reproduces the same signature on its own, so it is not the
resume. The next lever is the perception, not the reward: the agent sees the
line every 10 m, and the plan's own Phase C-4 lever doubles that density,
which needs a full retrain from scratch.

The 2026-11-14 finetune tests a different lever first: the same reward and
from-scratch recipe, but a reference line from a better ghost. The gates and
the start sequence are in `docs/V5_FINETUNE.md`.
