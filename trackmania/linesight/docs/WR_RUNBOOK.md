# World record line runbook

Everything needed to train an agent on the A13-Race world record's line. The
ghost is in `ghosts/A13-Race_WR_Axell_26.400.Replay.Gbx`; the line is built,
validated and ready for the v5 lineage.

## What is the target

| Reference | Lap time | Where it comes from |
|---|---|---|
| World record | **26.40 s** | Axell, the community record on A13-Race |
| Gold time | 33.79 s | the benchmark's gold reference |
| Author time | 31.70 s | the map's author |
| The line we train on today | the 32.33 s reference lap | `maps/A13-Race_0.5m_cl_ext5.npy` |
| The saved policy | 39.9 s mean, 36.45 s best | `save/a13_iqn_v2` |

The world record is 6 s faster than the reference lap we train on today, and
the agent tracks its line four to eight times worse than the reference lap does
(5.6 m against 1.3 m of mean lateral error in the loop). So the world record's
line is the right target, and it is also the hardest one to hold. That is the
point of the experiment.

## Step 1: the ghost file (done 2026-11-12)

Both ghosts are in `ghosts/`, downloaded from the community site and named by
the rule in `ghosts/README.md`:

| File | Route |
|---|---|
| `ghosts/A13-Race_WR_Axell_26.400.Replay.Gbx` | the 26.400 s world record; the WR v1 line, on hold at 1,944 m |
| `ghosts/A13-Race_ALT_Wirtual_28.080.Replay.Gbx` | the 28.080 s alternate route; the WR v2 line (`A13-Race_0.5m_cl_wr2.npy`), built from its own path |

The map's own file has zero ghost classes and the game's ghost cache was empty,
so the files had to be fetched once. To re-check a ghost at any time:

```powershell
C:\Users\eminha\miniconda3\envs\linesight\python.exe -u scripts\inspect_ghost.py `
  --ghost ghosts\A13-Race_WR_Axell_26.400.Replay.Gbx
```

Expected: 26.400 s, 265 records at 100 ms, 2,163.9 m, monotone forward, last
position (362.7, 158.2, 211.6).

## Step 2: build the line and check it

The world record does not drive a lateral variation of the ext5 line. After the
Great Ramp it leaves the reference route, flies over the outbound loop and lands
on the final sector. `build_ghost_line.py` only retargets the lateral x
coordinate and keeps y and z, so it cannot represent that route.
`build_wr_line.py` builds the line from the ghost's own path: it cuts the ghost
at the finish record, resamples the path at 0.5 m with the project's own
`extract_cp_distance_interval`, and keeps the recorded height, because the jump
is part of the route.

```powershell
cd C:\Users\eminha\Documents\Projects\RL\Trackmania\linesight

C:\Users\eminha\miniconda3\envs\linesight\python.exe -u scripts\build_wr_line.py `
  --ghost ghosts\A13-Race_WR_Axell_26.400.Replay.Gbx `
  --out maps\A13-Race_0.5m_cl_wr.npy --report
```

What the report has to show (measured 2026-11-12):

| Check | Expected |
|---|---|
| race time / records | 26.400 s, 265 records at 100 ms, 2,163.9 m |
| line points | 4,329 raw points, 5,349 loaded (20 preamble + 4,329 + 1,000 extrapolation) |
| spacing | 0.458 to 0.500 m, mean 0.500 m |
| finish zone index | 4,348, 9.68 m from the arch block centre |
| checkpoint binding | start 1.96 m at index 30, CP1 9.38 m at index 1,320, finish 7.11 m at index 4,361, bound at 4,348, tolerance 12.0 m |
| ghost to line | mean 0.168 m, max 1.416 m at record 222 |
| sharp reversals | 0 |

Then walk the ghost on its own line and confirm it reaches the finish without a
backward fold:

```powershell
C:\Users\eminha\miniconda3\envs\linesight\python.exe -u scripts\check_ghost_checkpoints.py `
  --ghost ghosts\A13-Race_WR_Axell_26.400.Replay.Gbx --base A13-Race_0.5m_cl_wr.npy
C:\Users\eminha\miniconda3\envs\linesight\python.exe -u scripts\walk_ghost_zones.py `
  --ghost ghosts\A13-Race_WR_Axell_26.400.Replay.Gbx --base A13-Race_0.5m_cl_wr.npy --step-ms 10
```

Expected: the walk reaches zone 4,348 and stops there at about 26.4 s. The
shortcut flight passes within 7 to 50 m of the outbound loop, but the zone index
still advances monotonically on the WR line, so the 45 m virtual checkpoint
limit is not ambiguous.

Why the height is kept: the ext5 line was built from a ground centre line, so
its height is the road. The WR line's virtual checkpoints must go through the
air with the car; flattening the jump would put the checkpoints on the road
under the flight and the tracker would lose the car.

## Step 3: prepare the lineage

```powershell
C:\Users\eminha\miniconda3\envs\linesight\python.exe -u scripts\prepare_next_lineage.py `
  --run-name a13_iqn_v5 --line A13-Race_0.5m_cl_wr.npy --buffer 500000 --start-learn 250000 `
  --perturb-first-action 1.0 --zone-profile wr
```

`train.py` copies `config.py` to `config_copy.py` itself at startup, so there is
no manual copy step. That copy is also why the guard exists: the live job
reloads `config_copy.py` every loop, and a manual copy of a different
`config.py` over it would resize the buffer in place. The guard checks only the
`linesight` environment's python and ignores its own process, so the Telegram
bot no longer trips it. Use `--force` only after confirming with
`scripts\stop_real_run.ps1` that no trainer is alive.

### Why the WR line needs its own zone profile

The ext5 zone constants describe a 2,931 m line that finishes at zone 5,872.
The WR line is 2,163.9 m and finishes at zone 4,348, so four ext5 features are
beyond the WR finish and silently inert: the takeoff seed (4,850-5,100), the
boost seed (5,550-5,730), the health filter (zones >= 5,400) and the
final-straight gate (zones >= 5,450). `--zone-profile wr` appends a measured
override block:

| Feature | ext5 zones | WR zones | Why |
|---|---|---|---|
| CP1 | 1,343 | 1,320 | checkpoint binding on the WR line |
| Great Ramp approach and takeoff | 3,200-3,800 | 3,200-3,660 | the ghost starts climbing at 3,478 and leaves the ramp at about 3,660 |
| shortcut flight | none | 3,660-4,080 | y rises from 175.9 to 193.7 m and returns to 168 m |
| landing | 3,735-4,041 | 4,080-4,142 | the ghost touches down at x 379.8 and moves to x 362.6 |
| final sector and boost | 5,450-5,872 | 4,142-4,348 | the ghost accelerates from 81 to 100.6 m/s |
| takeoff seed | 4,850-5,100 | 3,200-3,660 | 10 percent of rollouts |
| boost seed | 5,550-5,730 | 4,142-4,240 | 7 percent of rollouts, spawn 4,142-4,200 |
| health filter and final-straight gate | >= 5,400 / 5,450 | >= 4,080 | the landing and the final platform |

The corridor geometry is not changed: the WR landing at x 379.8 and the final
sector at x 359 to 362 are inside the measured band (left edge 356, right edge
line plus 14 m). The brake-tax window 5,050-5,450 is beyond the WR finish and is
inert on this line; the reward is unchanged.

The ingredients, and why each is there:

| Ingredient | Why | Evidence |
|---|---|---|
| the world record's line | the fastest line on the map | the reference lap is 6 s faster than the policy, and the policy tracks its line 4 to 8 times worse than the reference does |
| the world record's own jump landing | the shortcut flight and landing are inside the line, so the checkpoints go through the air with the car | the line was built from the ghost's height, mean 0.168 m from the ghost; flattening it would put the checkpoints under the flight. The ext6 landing is the fallback if the flip cannot be learned |
| a 500,000 memory buffer | the value function was memorising a 50,000 transition buffer | at 50,000 the held-out loss ran to 2.9 times the training loss; when the buffer doubled the gap closed to 1.01 and the finish rate went from 5 percent back to 65 percent |
| the reward unchanged | the reward does prefer a fast finish over a crawl | a fast finish nets -6.5 against the crawl's -15.7 |
| one random first action per attempt | the game is deterministic, so a greedy policy restarts from the same state and replays the same inputs forever | the A12 experiment hit this lock and used exactly this countermeasure for the whole record hunt (06:03 to 06:43) |

The last row is why the run is not simply exploitation-heavy. A high
exploitation setting makes the policy repeat one attempt, not refine it. With
`first_action_perturbation_probability = 1.0` every perturbed attempt starts
with one random action and the rest of the lap is the greedy policy, so the
approach is still exploited but no two attempts are identical. It is a no-op
when set to `0.0`, which is the shipped default, so the saved lineages are
unaffected.

Two details of the mechanism, measured on 2026-11-12:

| Detail | Effect |
|---|---|
| the map cycle has four A13 entries with the explo flag and one without | four of every five rollouts are perturbed; the clean fifth is the like-for-like comparison with v4's 72 percent finish rate |
| `launch_assist_enabled = True` rewrites any action below 2 m/s to `action_idx % 3` | at a standing line start the first action is one of accelerate straight, left or right, not all 12, and that assisted frame is not stored; curriculum starts captured above 2 m/s keep the full 12-way choice |

So the headline finish rate of this run is not directly comparable to v4's
72 percent, which was measured without perturbation. Read the clean fifth, or
compare the trend, not the absolute number.

The 500,000 entry is the third step of the buffer schedule, not the first: the
run learns from 50,000, grows to 100,000 at 5M frames, and at 7M frames the
capacity jumps to 500,000 and the warm-up threshold to 250,000. The learner
pauses updates until the buffer refills from 100,000 to 250,000, which is about
an hour of collection. That pause is the price of the larger buffer; it is
expected and it is not a stall.

## Step 4: start and watch

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start_real_run.ps1
C:\Users\eminha\miniconda3\envs\linesight\python.exe -u scripts\watch_from_log.py `
  --log (Get-ChildItem logs\train_*.log | Sort-Object LastWriteTime | Select-Object -Last 1).FullName --run a13_iqn_v5
```

Read the watch from the log, not from TensorBoard: on 2026-11-12 the event file
of the from-scratch run stopped parsing at 17:38 and the accumulator served
scalars up to 20 minutes old because it decides whether to re-read by a frozen
file modification time. Since 2026-11-13 TensorBoard is also wrapped in
`SafeSummaryWriter`: a failed event-file write prints a warning and opens a
fresh file in the same directory instead of killing the learner, so the graphs
can lose a scalar but never the run.

The first reading that matters is the curriculum progress: the from-scratch run
reached the arch in 2.8 hours and the first finished lap in 3.4 hours.

## What the previous runs tell us to expect

| Run | Started | Outcome |
|---|---|---|
| the v2 lineage resumed from the 18:20 weights | three times | collapsed in 40 to 70 minutes every time, faster before learning and then unreliable |
| the from-scratch run under the current code | 2026-11-12 10:07 | reached the arch in 2.8 hours, collapsed once at 2.45M frames, recovered when its buffer doubled, best lap 40.950 s, 72 percent finishing at the end |
| the first v5 launch | 2026-11-12 21:46 | crashed at 21:59:52 with `gather(): Expected dtype int64`; the perturbation stored a Python int action, which collated as int32. Fixed in `fast_collate_cpu` (action pinned to int64), resumed at 22:40:28 from the 21:57 checkpoint |
| the second v5 crash | 2026-11-13 03:02:49 | TensorBoard's worker thread hit a transient `FileNotFoundError` on its event file, and the next `add_scalar` re-raised it and killed the learner at 862k memories. Fixed with `SafeSummaryWriter` (`trackmania_rl/safe_tensorboard.py`): a logging failure prints a warning, drops the broken writer and opens a fresh event file, so training continues |

The from-scratch run's state is kept in `save/a13_iqn_v4` with 24 snapshots, and
its exact config survives in `save/a13_iqn_v4/config.bak.py` and
`config_files/config_archive/config_v4_20261112_1822_final.py`. To resume it,
restore that config first, because `config.py` now describes v5:

```powershell
Copy-Item save\a13_iqn_v4\config.bak.py config_files\config.py -Force
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start_real_run.ps1
```

Do not just point `run_name` back at v4: that would leave the WR line, the WR
zone profile, the 500k buffer and the 1.0 perturbation in place, and its
ext5-trained weights would resume on the WR line, the exact mismatch that broke
every resumed run in this project.

## WR v2: the alternate route, from scratch (started 2026-11-16 15:50)

The first WR run stalled at 1,944 m with no finishes and is on hold in
`save/a13_iqn_wr`. The 26.400 s line asks the agent to fly the Great Ramp into
a landing it never found. The second attempt uses the 28.080 s alternate route
instead: a shortcut too, so still faster than the author medal, but it keeps the
car on the road.

| Item | Value |
|---|---|
| Ghost | `ghosts/A13-Race_ALT_Wirtual_28.080.Replay.Gbx` |
| Line | `maps/A13-Race_0.5m_cl_wr2.npy`, built by `build_wr_line.py` from the ghost's own path (2,474 rows, finish zone 2,493) |
| Config | `config_files/config_wr_v2.py`, `run_name = "a13_iqn_wr_v2"` |
| Tests | `scripts/test_wr_v2_config.py`, 9 tests |
| Takeoff seeds | capture 1,820 to 2,020, spawn 1,820 to 1,955 |
| Boost seeds | capture 2,150 to 2,350, spawn 2,150 to 2,195 |
| Health / final straight | both from zone 2,114 (the touchdown of the shortcut) |
| Recipe | from scratch, 500,000 memories, learning after 250,000, perturbation 1.0, `curriculum_max_states = 900` |

The zone profile is the one thing that cannot be copied from WR v1: the ALT
route is 1,236 m long, so every zone-tuned window moves. The anchor zones above
were measured on the ghost against the built line.

The first performance report is `docs/WR_V2_PERFORMANCE_REPORT_20261116.md`:
throughput, learning statistics, coverage, baseline comparison and incidents
through 2026-11-16 18:48.

Start it with:

```powershell
cd C:\Users\eminha\Documents\Projects\RL\Trackmania\linesight
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\stop_real_run.ps1
Copy-Item config_files\config_wr_v2.py config_files\config.py -Force
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start_real_run.ps1
```

## ALT fallback decision (2026-11-19)

The ALT lineage was stopped. Its archive remains at `save/a13_iqn_wr_v2`, but
it is not the active path. The audit and measured evidence are in
`docs/ALT_LINE_AUDIT_20261119.md`. The active fallback is the v5 normal-route
lineage, built from the user's 31.430 s ghost, which beats the author's
31.700 s medal. `save/a13_iqn_v2` remains the frozen deliverable.

