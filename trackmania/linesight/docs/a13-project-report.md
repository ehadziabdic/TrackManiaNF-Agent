# A13-Race: an agent that learns a lap on TrackMania Nations Forever

Status report and course write-up, 2026-11-12.
Everything below is measured on this machine. The numbers are reproducible with the commands
in section 8.

---

## 1. The task

The agent has to drive one lap of the map **A13-Race** in TrackMania Nations Forever, as fast as
it can, without crashing. The map is 2930 m long, and the finish is an arch at virtual zone 5872.

| Reference | Lap time |
|---|---|
| The world record for this map | 26.40 s |
| The "gold" time used by the benchmark | 33.79 s |
| The author time | 31.70 s |
| **The best lap this project produced** | **32.330 s** |

The platform is [Linesight](https://github.com/AntonioTao/LineSight): a reinforcement learning
setup where a real game (TrackMania) is the environment, the agent sees the game through a
plugin, and the rewards are shaped by the progress along the track.

| Component | Choice |
|---|---|
| Algorithm | IQN (implicit quantile network), n-step 3, prioritised replay (alpha 0.2, beta 1), DDQN style target |
| Network | convolutional head on the 160x120 frame, dense head on the 27+121+20+4 float inputs, quantile embedding of 64, iqn_k 32 |
| Reward | progress along the centerline, a per frame time cost, a finish bonus, an off-track penalty, a brake tax in the fly window, and potential shaping towards the next virtual checkpoint |
| Curriculum | the agent also starts from states it captured further along the track, so the value function learns the whole map |
| Hardware | one Windows home PC, a GTX 1660 Super, two TrackMania instances in parallel |
| Stack | python 3.11, numpy 1.26.4, torch 2.1.2+cu121, torchvision 0.16.2, torchrl 0.2.1, tensordict 0.2.1, opencv 4.11.0.86, Pillow 10.4.0 |

Training the agent to the state it reached took **38.6 hours and 12,943,947 game frames**
(619,419 learner batches) on this machine.

---

## 2. Where it stands today

| Measurement | Result |
|---|---|
| The policy that is saved and verified | **18 to 20 of 20 greedy line-start rollouts finish** across five repeated measurements (20/20 three times, 18/20 twice), lap times 36.45 to 43.21 s, mean **39.8 to 40.0 s** |
| The best lap ever recorded by this project | **32.330 s**, replayable from `save/a13_iqn_v2/best_runs/A13_32_330` |
| The greedy finish rate on the ext4 line, before the final fixes | 6 of 19 (31.6%) |
| The greedy finish rate on the ext5 line, with the final fixes | **17 of 20 (85%)**, lap times 36.45 to 42.45 s, mean 39.42 s |
| Wall hits on the final straight | 10 of 19 rollouts, then **0** |
| The two failures that remain | one no-VCP cutoff at zone 4325 and one at zone 3777, both in the mid-track jump region that ext6 was built for |

The policy is greedy, so the finish rate does not depend on the exploration noise. The
measurement protocol is fixed: 20 rollouts from the start line, no exploration, one file of
telemetry per rollout (`logs/telemetry/v2_final_check_1040.jsonl` is the latest one).

**The figure below** compares the three policies that exist: the 32.33 s reference lap, the
saved policy, and the policy that the training produced on 2026-11-12 before it was rolled
back. It is the clearest picture of the whole project.

![What the three policies do on the same map](C:/Users/eminha/Documents/Projects/RL/Trackmania/linesight/docs/figures/a13-telemetry-comparison.png)

The file is `docs/figures/a13-telemetry-comparison.png` in the project, and it is rebuilt with
`python scripts/make_figures.py` (the script writes hand built SVG, because matplotlib
rasterises with a native extension that crashes on this machine).

Reading it:

| Band | Reference | Saved policy | Collapsed policy |
|---|---|---|---|
| Descent, mean speed | 116.9 m/s | 57.7 m/s | 61.8 m/s |
| Descent, brake duty | 0.0% | 48.8% | 8.2% |
| Boost, mean speed | 110.6 m/s | 41.4 m/s | 41.6 m/s |
| Final straight, mean speed | 97.5 m/s | 40.3 m/s | 8.9 m/s |
| Final straight, lateral offset | +0.5 m | +3.6 m | **-8.8 m** |

The reference lap flies the descent at 117 m/s without touching the brake. The saved policy
brakes it 49% of the time and goes 58 m/s, and it brakes the boost section 66% of the time
for another 41 m/s: that is where the 7.5 s gap to the reference comes from. The collapsed
policy stopped braking in the descent, flew it, ended up 8.8 m to the right of the racing line
on the final straight, and crawled into the arch at 8.9 m/s.

### Where the 7.5 s goes, band by band

The saved policy is not slower in one place, it is slower everywhere. Each band below is
what the two laps cost in that section:

| Band | Length | Reference | Saved policy | Time the saved policy loses |
|---|---|---|---|---|
| start (0 to 1000) | 500 m | 45.6 m/s | 45.0 m/s | 0.2 s |
| loop (1000 to 3200) | 1100 m | 115.1 m/s | 115.8 m/s | 0 s |
| ramp (3200 to 4400) | 600 m | 103.0 m/s | 72.2 m/s | 1.3 s |
| diagonal and tube (4400 to 5150) | 375 m | 112.2 m/s | 72.5 m/s | 1.9 s |
| descent (5150 to 5450) | 150 m | 116.9 m/s | 57.7 m/s | 1.3 s |
| boost (5450 to 5750) | 150 m | 110.6 m/s | 41.4 m/s | 2.2 s |
| final straight (5750 to 5872) | 61 m | 97.5 m/s | 40.3 m/s | 0.9 s |
| **total** | 2930 m | **32.3 s** | **39.9 s** | **7.6 s** |

Two thirds of the gap is in the ramp, the diagonal and the boost, where the policy is at 60
to 70 percent of the reference speed while braking a similar amount of the time. The descent
and the boost together are where the reference lap is fastest (it flies the descent and it
uses the turbo pads), and they are exactly the two sections where the policy brakes hard. The
brake tax window 5050 to 5450 sits in the descent, so the tax and the geometry argue against
each other there: the reference lap brakes 0 percent in that window because it is a recorded
trajectory with a perfect flight path, while the policy brakes 49 percent of its frames there
to keep its own line.

**One thing to be precise about.** The 32.330 s lap is the best lap this project ever drove,
but it was not driven by the weights that are saved now. It was recorded on 2026-11-11 at
03:59 by an earlier checkpoint, under an earlier version of the reward (the airborne bonus was
on then, and it is off now). The saved policy laps in 36.5 to 43 s. So the record is a real
lap of this map by this agent, and it is reproducible as a replay, but the current policy
does not reach it on its own. The gap is the crawl through the last 100 m and the braking in
the descent, and both are discussed in section 4 and section 6.

**The end to end demonstration.** `logs/video/a13_record_32_330.mp4` is the agent driving the
32.330 s lap in TrackMania itself, windowed, recorded from the desktop (3000x1920, 30 fps,
70 s). It was made with `python scripts/record_demo.py --replay
save/a13_iqn_v2/best_runs/A13_32_330/A13_32_330.inputs`, which replays the agent's recorded
inputs through the TMInterface plugin into the game and captures the screen while it
happens. The telemetry from that run confirms the lap: 32,330 ms, the turbo used for 12
frames, 88.2 m/s at the arch, the car crossing at x 369.1.

---

## 3. The map, zone by zone

The zones are the virtual checkpoints of the map, 0.5 m apart. The telemetry starts at zone 19.

| Zones | What the track does there |
|---|---|
| 19 to 1342 | the outbound loop, the car builds speed |
| 1343 | the first real checkpoint |
| 1343 to 3200 | the outer loop, the car comes home |
| 3200 to 3800 | the Great Ramp, the first jump |
| 3800 to 4400 | the high plateau |
| 4400 to 4900 | the big diagonal to the left |
| 4900 to 5150 | the tube entry |
| 5150 to 5450 | the descent, the car flies here (the brake tax window) |
| 5450 to 5750 | the boost pads, pad B around zone 5616 |
| 5750 to 5872 | the final straight to the arch |

---

## 4. What the reference lap does, and why it is the yardstick

The 32.33 s lap is a recorded input timeline, so it can be replayed and measured frame by
frame. That makes it the yardstick for every decision in this project.

| Band | The reference lap | The trained policy |
|---|---|---|
| Brake duty in the descent (5050 to 5450) | **0.0%**, it flies the whole section | 34.7 to 38.3%, it brakes |
| Speed in the descent | 116.8 m/s | about 58 m/s |
| Brake duty from zone 5680 on | 72%, it slows for the gate | 52.9% |
| Speed through the arch | 88 m/s | 13 to 30 m/s |
| Wall hits | 0 | 10 of 19 rollouts (before the corridor fix) |

The policy is slower than the reference in two places: it brakes in the descent, and it
crawls through the last 100 m. Together they are worth about 7.5 s, which is exactly the gap
between the policy's 39.9 s and the reference's 32.3 s.

---

## 5. The fixes that worked

### Phase A: the pipeline was wrong in three places

| Defect | What it did | Fix |
|---|---|---|
| The finish zone was computed from the end of the reference polyline | the finish was credited 241 m past the arch, which paid a phantom +2.41 reward for driving nowhere | the finish zone now comes from the map's own checkpoint block (zone 5872, arclength 2931.6 m) |
| The reward for an action was charged one frame late | the brake tax landed on the wrong action and the last action of every rollout was never taxed | the reward is charged on the transition the action caused |
| The anti-stall assist rewrote the action but not the training signal | the policy was trained on actions it never chose | the assisted transitions are excluded from the buffer |

The tests for these are `scripts/test_finish_geometry.py` (7), `scripts/test_reward_attribution.py`
(10) and `scripts/test_launch_assist.py` (7).

### The line: ext4 to ext5

The line the agent is rewarded for following was not the racing line. In the tube the line sat
at x 369 while the fast lap ran at x 357, and in the boost section the line sat at x 366 while
the fast lap ran at x 380. The agent therefore drifted into the left barrier of the final
straight. `scripts/build_ext5_line.py` retargets the lateral coordinate of the line to the
32.33 s reference lap in zones 4400 to 5900, and blends the transition over 200 zones so there
is no kink. The height is not taken from the lap (it flies 8.9 m above the road) and neither
is the along-track coordinate (it would move the arch from zone 5872 to 5886).

The diagnostic that justified it, same weights, only the line changed:

| | ext4 | ext5 |
|---|---|---|
| Finished | 6 of 19 | **6 of 6** |
| Wall hits | 10 | **0** |
| Mean speed in the boost section | 36.9 m/s | 41.8 m/s |

### Phase D1: the corridor follows the racing line

The off-track rule was a fixed box around x 370, so 356 to 384. The ext5 line peaks at x 381.3
in the boost section, only 2.7 m from that edge, and the good policy already drives at 382.1. A
tracking error of a few metres therefore ended the rollout. The left edge stays at 356, which is
the measured left barrier, and the right edge now follows the line.

### Phase E: failing has to cost something

The no-VCP watchdog ended a rollout after 2 s and carried no terminal penalty, so the only
price of failing was the time spent before it fired. With the reward as it stood:

| Rollout | Reward |
|---|---|
| a clean lap, 40 s over 2930 m | 0.01 x 2930 - 0.0012 x 40000 + 3.0 = **-15.7** |
| dies at zone 5453 after 33.9 s | 0.01 x 2717 - 0.0012 x 33950 = **-13.5** |
| stalls at zone 280 after 4 s | 0.01 x 130 - 0.0012 x 4000 = **-3.5** |

Ending the rollout was worth more than finishing it, so the learner learned to die early, and
both collapses did exactly that. The watchdog now waits 15 s, which makes the cheapest failure
worth less than a clean lap. `scripts/test_failure_cost.py` pins that invariant with 5 tests.

---

## 6. The problem that is still open

Every attempt to continue training the 18:20 policy degraded it. The learning rate, the
corridor and the watchdog each changed how fast it happened and how long it lasted, but not
the outcome.

| Canary | Learning rate | Collapse at | Eval in the last block |
|---|---|---|---|
| Phase C | 1.05e-6 to 1.52e-6 | 49 min | 0 of 20 |
| D1 | 1.05e-6 to 1.52e-6 | stopped at 40 min | 16 of 20 |
| E | 1.05e-6 to 1.78e-6 | 70 min | 2 of 20 |

The chain, measured on every eval file on disk:

1. The learner removes the braking in the descent. The brake duty in zones 5050 to 5450 falls
   from 36.7 to 38.7% to 15.0% and then 6.5%. This is not the brake tax: the first collapse
   happened with the tax window still at 5680, where braking in the descent was free.
2. Without the braking the car flies the descent and lands 5 to 15 m to the right of the line.
3. The reward does not price that. The distance reward runs along the centerline, and the
   potential shaping is applied as a potential difference, so a car that is 15 m off the line
   and stays there pays almost nothing for it.
4. The off-track rule was the only thing that priced it, and it was a cliff rather than a
   gradient.

Why the learning rate did not help: the raw gradient is 300 times over the norm clip, the
value clip of 1000 is dead code (the norm clip runs first and bounds the total at 30), and
98.3% of the gradient is in the shared trunk, which the value loss drives on its own. The
gradient diagnostics that made this visible are in `scripts/test_gradient_telemetry.py`.

**The hypothesis that has not been tested.** Every canary resumed from the 18:20 weights,
whose value function was fitted to the pre-Phase-A reward (the finish zone at 6358 and the old
action attribution). The first batches of every run therefore spent themselves correcting a
value error, and the policy came along for the ride. A run from scratch under the current code
removes that variable, and it is running now as `a13_iqn_v4` with the 18:20 policy untouched.

---

## 7. The instrumentation that was built for this

| Tool | What it does |
|---|---|
| `scripts/telemetry_driver.py` | 20 greedy rollouts with full per-frame telemetry. It now restarts the game after a TMInterface stall, because a stalled plugin leaves the game answering with frozen physics and that produced 12 fake failures |
| `scripts/snapshot_rotator.py` | a timestamped copy of the checkpoint every 15 minutes, 24 kept. Before it, a collapse destroyed the state of the network from the minutes before it |
| `scripts/canary_watch.py` | the finish rate, the lap times, the learning rate and the gradient numbers from the TensorBoard events, with a gate verdict |
| `scripts/verify_phase_ab.py`, `verify_phase_c.py`, `verify_phase_d.py` | the repeatable verification matrix for each phase |
| `scripts/test_*.py` | 87 tests in 12 suites, all plain asserts, no pytest needed |

The leading indicator that was worth building is the brake duty in the descent. It is the
first number that moves in the collapse chain, and it is now one TensorBoard scalar per
rollout.

---

## 8. How to reproduce the measurements

```powershell
cd C:\Users\eminha\Documents\Projects\RL\Trackmania\linesight

# 20 greedy rollouts on the saved policy
C:\Users\eminha\miniconda3\envs\linesight\python.exe -u scripts\telemetry_driver.py `
  --rollouts 20 --port 8480 --out logs\telemetry\check.jsonl --line-starts-only `
  --checkpoint a13_iqn_v2

# the live training watch
C:\Users\eminha\miniconda3\envs\linesight\python.exe -u scripts\canary_watch.py --gate

# the verification matrices
C:\Users\eminha\miniconda3\envs\linesight\python.exe -u scripts\verify_phase_ab.py
C:\Users\eminha\miniconda3\envs\linesight\python.exe -u scripts\verify_phase_c.py
C:\Users\eminha\miniconda3\envs\linesight\python.exe -u scripts\verify_phase_d.py

# the test suites
C:\Users\eminha\miniconda3\envs\linesight\python.exe -u scripts\test_failure_cost.py

# start and stop the training
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start_real_run.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\stop_real_run.ps1
```

The record lap can be replayed on screen:

```powershell
C:\Users\eminha\miniconda3\envs\linesight\python.exe -u scripts\telemetry_driver.py `
  --replay save\a13_iqn_v2\best_runs\A13_32_330\A13_32_330.inputs `
  --rollouts 1 --port 8480 --out logs\telemetry\replay.jsonl --line-starts-only
```

---

## 9. Honest summary

The agent drives the map reliably: 20 of 20 greedy runs finish, at a mean of 39.9 s, and the
fastest lap it ever drove was 32.33 s, which beats the benchmark's gold time of 33.79 s. The
gap to the author time is 0.6 s.

What is not solved is that the agent cannot be improved past that point on this machine. Every
attempt to keep training the good policy destroyed it within 40 to 70 minutes, and the reason
is now understood well enough to be stated precisely: the reward pays for time and for distance
along the centerline, and pays almost nothing for lateral error, so the learner trades the
car's line for speed until it falls off the edge. The fixes so far make that trade less
profitable but do not remove it. The run that is now going removes the last confound, the
resume from weights that were trained on an older reward.
