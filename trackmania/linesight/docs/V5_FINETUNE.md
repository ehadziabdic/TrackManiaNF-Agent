# v5 finetune: from scratch on the user's reference line

The deliverable is frozen at `save/a13_iqn_v2` and its 32.330 s record lap.
This run is the second attempt at a faster lap: a fresh policy, trained from
scratch on a full-lap reference line taken from the user's 31.430 s ghost
(author medal 31.700 s). It replaces the old from-scratch run on the
world-record line; that run is now `save/a13_iqn_wr` and is on hold.

## What is prepared

| Item | State |
|---|---|
| The lineage slot | `save/a13_iqn_v5` is free (`save`, snapshots and TensorBoard); the old v5 data is under `a13_iqn_wr` |
| The dormant config | `config_files/config_v5_finetune.py` |
| The line | `maps/A13-Race_0.5m_cl_v5.npy`, built by the installer from the ghost |
| The installer | `scripts/install_v5_line.py` |
| The tests | `scripts/test_v5_line_install.py`, 14 tests |
| The live run | v5 with graded final-sector lateral penalty, resumed 2026-11-20 03:20 from the pre-seed checkpoint; final-seed span removed, brake tax unchanged |

The v5 config copies the WR recipe: from scratch (no checkpoint), a
500,000-memory buffer, learning after 250,000 memories, first-action
perturbation 1.0, the launch assist, A13 only, two collectors. The reward and
the corridor are unchanged. No ghost or overlay is drawn in the frames.

## What the installer accepts

| Gate | Value | Why |
|---|---|---|
| Map | UID `K27AW3HYV47qqqXentunIoUERu8`, name `A13-Race` | a replay of another map must not become the line |
| Route | starts at zone 19 to 30, reaches at least zone 5,862 | the WR shortcut stalls at zone 1,343; the slower ALT route walks backward |
| Direction | 0 backward zone steps | Linesight's zone walk cannot represent a reversal |
| Continuity | no jump over 100 zones | a cut, a respawn or a teleport |
| Tracking | every record within 45.0 m of the ext5 line | the zone tracker can stall past that distance |
| Race time | 20 to 60 s, and at most 32.330 s unless `--allow-slow` | a slower ghost is not the intended stronger line |
| Final corridor | the built line stays right of x = 356 | the fixed left barrier of the final straight |
| Output | 6,339 rows, finish zone 5,872, the height unchanged, x and z equal to the ghost's position at that zone | the real checkpoints and the ground reference must not move |
| Following | mean ghost-to-line distance at most 2.0 m | catches a wrong zone-to-row mapping |

The line follows the ghost's horizontal path: at every ext5 zone, x and z are
the ghost's recorded position at that zone. The height stays the ext5 line's,
because the final-straight rules use it as the ground reference (a car below
the line is off-track). Keeping ext5's zone numbering is what keeps the finish
zone at 5,872 and every ext5 zone constant valid: takeoff seeds 4,850 to 5,100,
boost seeds 5,550 to 5,730, final-straight gates from 5,450.

The earlier x-only replacement assumed world x is the lateral axis. On this
route 43.5% of the ext5 rows run more than 45° away from z, where world x is
along-track instead; the installer rejected that build at 3.39 m mean distance
from the ghost (limit 2.0). The current build measures 0.15 m mean and 2.38 m
max.

The zone-to-row mapping uses the loaded line's 20-row preamble
(`n_zone_centers_extrapolate_before_start_of_map`). The old `row = zone - 1`
applied the profile 20 rows early, a mean 5.1 m and at most 10.5 m shift; the
installer's following gate would catch that class of error again.

## Installing a ghost

Put the file anywhere readable (the game's `Tracks/Replays` folder is fine),
then run:

```powershell
cd C:\Users\eminha\Documents\Projects\RL\Trackmania\linesight
C:\Users\eminha\miniconda3\envs\linesight\python.exe scripts\install_v5_line.py `
  --ghost "C:\Users\eminha\Documents\TrackMania\Tracks\Replays\<file>.Replay.Gbx"
```

A dry run builds and checks everything without touching the line or the
ghosts folder:

```powershell
C:\Users\eminha\miniconda3\envs\linesight\python.exe scripts\install_v5_line.py `
  --ghost "<file>" --dry-run --report
```

`--allow-slow` is for pipeline tests with a slower ghost, not for the real
run. The installer copies the ghost to
`ghosts/A13-Race_V5_<driver>_<time>.Replay.Gbx` and prints the next steps.
`--force` replaces an existing line or an existing ghost, and overrides the
guard that refuses to replace the line while the v5 run is training.

## Starting the run

Nothing is training right now. The WR v2 lineage (ALT line, 28.080 s ghost) is
prepared and takes the machine first; v5 goes second, once the WR v2 run has
been assessed. When that is done:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\stop_real_run.ps1
Copy-Item config_files\config_v5_finetune.py config_files\config.py
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start_real_run.ps1
```

`train.py` writes `config_files/config_copy.py` from `config.py` at startup;
do not copy it by hand. The new lineage starts in `save/a13_iqn_v5`; the
`save/_snapshots/a13_iqn_v5` history starts from zero.

## What to watch

| When | Check | Expected |
|---|---|---|
| +10 min | two game windows on 8478 and 8479, the trainer alive | no traceback |
| +30 min | the curriculum line in `logs/train_*.log` | rebuilds to about 1,800 m in 2 minutes, then climbs |
| +6 h | furthest zone and NMG | both rise; compare with the v4 and WR curves |
| day 1 | `save/a13_iqn_v5` exists and updates | no NaN, no collapse |
| day 2 to 3 | `scripts/watch_from_scratch.py` | first laps; compare the best with 32.330 s |

Training is stopped only through `scripts\stop_real_run.ps1`. A checkpoint is
not changed without asking. The game stays windowed and is never minimised.

## Reverting

| To resume | Do |
|---|---|
| the WR experiment | copy `config_files/config_archive/config_wr_20261114_1740_run.py` over `config.py`; the run name is already `a13_iqn_wr` |
| v4 | copy `config_files/config_archive/config_v4_20261112_1822_final.py` over `config.py`; the v4 resume recipe still applies |
| the deliverable | set `run_name = "a13_iqn_v2"` in `config.py`; `save/a13_iqn_v2` is untouched |

The v5 line file is harmless while another run is live, because only the
configured `run_name` and `map_cycle` decide what training loads.

The old PB-ghost line `maps/A13-Race_0.5m_cl_human.npy` used the previous
mapping and replaced only zones 4,400 and above. It stays as an artifact; the
installer builds the full line with the corrected mapping.
