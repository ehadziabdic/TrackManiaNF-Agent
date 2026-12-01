# WR v2 training performance report

Generated 2026-11-16 18:50. Data through 18:48 from
`logs/train_20261116_155022.log`, `tensorboard/a13_iqn_wr_v2` and
`save/a13_iqn_wr_v2`. The run started at 15:50:22 and was 2 h 58 min old.

## 1. Executive summary

| Area | Status | Evidence |
|---|---|---|
| Compute and process health | Green | 92% GPU use, 93% learner training time, no tracebacks, checkpoints rotating |
| Learning stability | Green | Train loss 283.1, test loss 281.2 (ratio 1.01), gradient median 1,256, no collapse signature |
| Track coverage | Amber | 759 m of 1,236 m (61%) and furthest zone 1,553 of 2,493 (62%), rising but behind the v4 baseline at the same age |
| Race results | Amber | Zero finished laps, every rollout ended at the 120 s cutoff |

The run is stable and learning. Its coverage curve is behind the from-scratch
v4 baseline at matched experience, and the first finished lap has not arrived
yet. The baseline's first lap came at 1,370,419 frames; WR v2 is at 1,471,268
frames, so the frame gap is small. At those same frames v4 had covered 98% of
its line against 61% here, which is the larger concern. Neither number is
decisive at three hours, but both are the first to watch.

## 2. Identity and setup

| Item | Value |
|---|---|
| Run name | `a13_iqn_wr_v2` |
| Line | `maps/A13-Race_0.5m_cl_wr2.npy`, 1,236.0 m, finish zone 2,493 |
| Ghost | `ghosts/A13-Race_ALT_Wirtual_28.080.Replay.Gbx` |
| Recipe | from scratch, no checkpoint, perturbation 1.0, 2 collectors, 10 m curriculum ladder, cap 900 states |
| Replay buffer schedule | 50k / learn at 20k at 0 frames, 100k / 75k at 2.5M frames, 500k / 250k at 3.5M frames; the nominal 5M and 7M thresholds are scaled by `global_schedule_speed = 0.5` |
| Zone profile | takeoff capture 1,820-2,020 and spawn 1,820-1,955; boost capture 2,150-2,350 and spawn 2,150-2,195; health and final straight from 2,114 |
| Cutoff | 120,000 ms |
| Checkpoint | `save/a13_iqn_wr_v2`, written 18:25:45, 15-minute rotator with 10 snapshots |

## 3. Throughput

| Metric | Value |
|---|---|
| Elapsed wall clock | 2 h 58 min |
| Reported training hours | 2.921 |
| Frames played | 1,471,268 |
| Memories generated | 597,655 |
| Batches done | 33,460 |
| Frames per hour | about 504,000 |
| Transitions learned per second | 2,476 |
| Time per batch | 0.199 s |
| Learner time training / testing / waiting | 93.4% / 3.2% / 1.6% |
| Worker time in rollout | 99.9% |
| GPU | GTX 1660 SUPER, 92% utilisation, 3.4 of 6.1 GB |

The early startup had 68% learner time waiting for workers; that settled to
1.6% once both collectors were feeding the buffer. Throughput is healthy and
is not the bottleneck.

## 4. Learning dynamics

| Metric | Value | Reading |
|---|---|---|
| Loss / held-out loss | 283.09 / 281.24 | Ratio 1.01, no overfitting gap |
| Gradient norm, total mean | 1,435 | Down from a 5,162 early peak |
| Gradient norm, median | 1,256 | Stable in the last windows |
| Gradient clip scale, mean | 0.031 | Clipping is active but not exploding |
| TD error, mean | 0.048 | Within the normal band for this stage |
| Priority mean | 0.469 | Uniform enough, no priority collapse |
| Learning rate | 5.299e-05 | On schedule, started at 9.075e-04 |
| Epsilon | 0.369 | Decaying from 1.0 |
| n-step | 3 | As configured |
| Average Q / Q at starting frame | -6.87 / -6.95 | Negative, similar to the baseline at this stage |
| Mean action gap | 0.0117 | Low, the policy is not yet strongly differentiating actions |

No sign of the failure pattern seen in the earlier v2 resumptions (braking
removed first, then finish rate collapsing). Loss and gradient statistics are
steady over the last several reporting windows.

## 5. Track performance

| Metric | Value |
|---|---|
| Curriculum states | 53, cap 900 |
| Curriculum furthest | 759 m of 1,236 m (61%) |
| Furthest zone in a rollout | 1,553 of 2,493 (62%) |
| Mean furthest zone, last 200k frames | 826 of 2,493 (33%) |
| Finished laps | 0, in 1,397 exploration and 349 evaluation rollouts |
| Race time, finished or cutoff | 120.000 s in every rollout |
| Best lap | none, `save/a13_iqn_wr_v2/best_runs` does not exist |
| Off-track terminations | none before the final straight, which this run has not reached |

Curriculum progress by memory count:

| Memories | States | Furthest |
|---:|---:|---:|
| 1k | 1 | 63 m |
| 122k | 4 | 262 m |
| 349k | 5 | 272 m |
| 405k | 13 | 347 m |
| 452k | 18 | 532 m |
| 500k | 39 | 636 m |
| 551k | 43 | 692 m |
| 594k | 53 | 759 m |

The curve was flat near 262 m until about 350k memories, then accelerated.
The takeoff seeds sit at zones 1,820-2,020, roughly 910-1,010 m, so the agent
has not yet reached the section that decides this lineage.

## 6. Baseline comparison

At matched frame count (1,471,268), using TensorBoard scalars:

| Metric | WR v2 now | v4 from scratch | WR v1, final |
|---|---:|---:|---:|
| Frames | 1,471,268 | 1,471,268 | 2,984,000 |
| Finished laps so far | 0 | 5, first at 1,372,895 | 0 |
| Furthest zone / line length | 1,553 / 2,493 (62%) | 5,860 / 5,872 (99.8%) | 3,909 / 4,348 (90%) |
| Curriculum distance | 759 / 1,236 m (61%) | 2,866 / 2,932 m (98%) | 1,944 / 2,164 m (90%) |
| Loss / held-out | 283 / 281 | 450 / 564 | 532 / 505 |
| Action gap | 0.0117 | 0.0501 | 0.0182 |

At matched memory count, normalised to each line's length:

| Memories | WR v2 | v4 from scratch |
|---:|---:|---:|
| 100k | 262 m, 21.2% | 239 m, 8.2% |
| 300k | 262 m, 21.2% | 239 m, 8.2% |
| 500k | 636 m, 51.5% | 1,772 m, 60.4% |
| 600k | 842 m, 68.1% | 2,866 m, 97.8% |

WR v2 was ahead early, then fell behind when v4 made its large curriculum jump
between 500k and 600k memories. The same jump has not happened yet here. At
600k memories v4 was at 97.8% of its line and WR v2 at 68.1%, so the gap is
roughly 30 percentage points, not just the absolute zone difference. v4's line
has a long final straight after its hard section, which let it cover the last
part quickly once the jump was learned; the ALT line has no such free stretch.

v4's finish-rate ramp, for reference:

| Frames | Finish rate |
|---|---:|
| 0 to 1,250k | 0% |
| 1,250k to 1,500k | 1.9% |
| 1,500k to 1,750k | 4.6% |
| 1,750k to 2,000k | 24.5% |
| 2,000k to 2,500k | about 34% |
| 2,750k to 3,000k | 46.9% |

v4 ended at 2,987,000 frames and 7.48 h with a 40.950 s best lap. WR v1 ended
at 2,984,000 frames with no finishes and was put on hold.

## 7. Health and incidents

| Event | Detail | Outcome |
|---|---|---|
| Fresh start | `weights1.torch` absent under `save/a13_iqn_wr_v2` | Expected, network built untrained |
| Game connection losses | 6 `ConnectionAbortedError` messages, mostly around 18:25 | Rollout restarted, both games back on 8478 and 8479 |
| Window focus | one `Could not focus game window` at 18:25 | Watchdog kept both windows windowed |
| Startup stderr | one 47-byte `TmForever.exe not found` at 15:50:31 | One-shot before the games launched |
| Tracebacks | none | Run continuous for 2 h 58 min |

## 8. Assessment and next checkpoints

Green: compute, stability, buffer growth, checkpoint rotation. No intervention
is needed on those.

Amber to red on pace, not yet on stability: coverage is the gap. The baseline's
first lap arrived 100k frames before where WR v2 is now, and at that point v4
had covered 98% of its line against 61% here. WR v2 has only reached the
approach to the takeoff. The next 30 to 60 minutes should produce either the
first finish or a clear signal that the shortcut landing needs more time.

| When | Check | Action if it fails |
|---|---|---|
| +30 min | first finished lap appears in `explo_race_finished_trained_A13` | keep watching, 100k frames of variance is normal |
| +1 h | finish rate above 0 and curriculum past 1,000 m | compare action gap and brake duty with the v4 curve |
| 2.5M and 3.5M frames | buffer grows to 100k / 75k, then 500k / 250k (`global_schedule_speed = 0.5`) | confirm the staircase and that loss stays stable |
| ~2M frames | no finish at all | investigate the takeoff and landing windows against the ALT anchors before touching the recipe |

See the addendum below for results through 2026-11-17 01:35. The 2M-frame
trigger is now moot: the first laps arrived at 2.47M frames.

Do not stop or change the recipe on the amber signals alone. The frozen
deliverable is `save/a13_iqn_v2` (39.9 s mean, 32.330 s best), `save/a13_iqn_wr`
is on hold, and the v5 line and config stay dormant until this run is assessed.
Stop only with `scripts\stop_real_run.ps1`.

## Addendum: 2026-11-17 01:35

State at 9 h 45 min: trainer PID 7252 alive, both games stable since the 18:25
restart, 4,421,525 frames, 2,718,400 memories, 9.67 reported training hours,
no tracebacks, 24 snapshots.

### The first finish already happened

| Event | Wall clock | Frames | Lap |
|---|---|---:|---:|
| First exploration finish | 2026-11-16 21:24:39 | 2,470,005 | 48.970 s |
| First evaluation finish | 2026-11-16 21:28:06 | 2,488,364 | 47.790 s |
| Fastest exploration lap | 2026-11-16 21:50:24 | 2,643,891 | 46.170 s |

There are now 35 exploration finishes and 5 evaluation finishes. None has
`started_from_line = True`, so `is_new_alltime_best` rejected them: there is no
`alltime_min_ms_A13` tag and no `save/a13_iqn_wr_v2/best_runs` folder. Those
laps began from curriculum states, not from the start line. The first *full*
lap comparable with the 32.330 s record has not happened.

### Pace

| Frames | Finish rate |
|---|---:|
| 2.0M to 2.5M | 0.1% |
| 2.5M to 3.0M | 0.9% |
| 3.0M to 3.5M | 1.1% |
| 3.5M to 4.0M | 1.7% |
| 4.0M to 4.5M | 1.4% |

The finish rate has flattened near 1.4%, and the best lap has not improved
since 21:50 on 2026-11-16. Coverage is nearly complete: curriculum 1,186 m of
1,236 m (96%), 476 states, furthest zone 2,489 of 2,493 (99.8%), with 144
takeoff seeds captured.

The final buffer tier (500k / learn at 250k) has been active since 3.5M frames,
because `global_schedule_speed = 0.5` scales the nominal 7M threshold. The
earlier statement in this report that it arrives at 7M frames was wrong.

### Estimate

The first completed lap is four hours old, at 46.170 s. A first from-the-line
lap is still missing. If the current 1.4% finish rate holds and roughly 20% of
rollouts start from the line, a from-line finish could appear within the next
one to three hours, but the observed 0 of 35 says those two factors are not
independent, so that is an optimistic bound rather than a forecast. The lap
times have been flat around 46 to 50 s for four hours, so there is currently no
evidence that a sub-32 s lap is close. If neither the finish rate nor the best
lap moves in the next two hours, the honest conclusion is a plateau, and the
run should be assessed against the frozen deliverable rather than simply left.

## Addendum 2: 2026-11-17 04:05

At 12 h 12 min: 5,515,739 frames, 3,352,500 memories, 12.20 reported training
hours, 56 exploration finishes, 5 evaluation finishes, best lap still 46.170 s
from 21:50 on 2026-11-16, median finished lap 49.5 s. No tracebacks, only 5
game connection losses in total, 24 snapshots, buffer in the 500k / 250k tier.

Finish rate by 500k frames: 0.1%, 0.9%, 1.1%, 1.7%, 1.5%, 0.8%, 1.4%. It has
been flat near 1.4% for 2.5M frames, and no lap has started from the line.
Learning statistics improved over the same period (loss 283 to 169, action gap
0.012 to 0.045), but the behavioural metrics did not. That is a plateau.

v4 went from its first finish to a stable 30% to 35% finish rate in about
0.6M frames and 1.5 h. WR v2 is 3.05M frames and 6 h 40 min past its first
finish and still at 1.4%. The baseline-based ETA for stable laps has already
been exceeded by several hours. An honest estimate is hours at best and
possibly never on this recipe without a change; there is no measurement that
supports a specific time. Assess this lineage against the frozen 32.330 s
deliverable rather than waiting on a curve that has not turned.

## Sources

- `logs/train_20261116_155022.log`: NMG, curriculum, errors, race ratios
- `tensorboard/a13_iqn_wr_v2` and `a13_iqn_wr_v2_2`: all scalar metrics and the matched-frame comparison
- `tensorboard/a13_iqn_v4` and `tensorboard/a13_iqn_wr`: baselines
- `save/a13_iqn_wr_v2` and `save/_snapshots/a13_iqn_wr_v2`: checkpoints
- `config_files/config.py`: live WR v2 recipe and schedule
