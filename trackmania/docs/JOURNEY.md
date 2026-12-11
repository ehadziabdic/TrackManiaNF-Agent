# A13-Race RL agent: the full journey from v1 to freeze

Audience: practitioner or expert reopening this project, with prior RL and Python familiarity and access to the frozen `trackmania/linesight` tree. Diátaxis mode: explanation (understanding-oriented, context and why, not a step-by-step tutorial or how-to). All claims below are traced to files on disk under `trackmania/linesight/`; any claim not directly supported by a file is explicitly labelled.

## Evidence legend

| Tag | Meaning |
|---|---|
| [measured] | Written in a source file as a measurement, or computed by the author of this document from files on disk (computation described in place). |
| [inference] | An interpretation or causal claim made by this document or by a cited source, not a direct measurement. |
| [caller] | Supplied in the task brief; cross-checked against disk where possible. |
| [code] | Read from the current working-tree code or a config file. |

Relative paths in this document are all relative to `trackmania/linesight/`, except the final media folder, which is relative to the RL root (`C:\Users\eminha\Documents\Projects\RL\`). No file was modified during the making of this document.

---

## 0. Setting and yardsticks

| Item | Value | Source |
|---|---|---|
| Map | A13-Race, 2930 m, finish at virtual zone 5872 | `docs/a13-project-report.md` |
| World record ghost | Axell, 26.400 s | `docs/WR_RUNBOOK.md`, `ghosts/A13-Race_WR_Axell_26.400.Replay.Gbx` |
| Author time | 31.700 s | `docs/a13-project-report.md` |
| Gold time (benchmark) | 33.790 s | `docs/a13-project-report.md` |
| User PB ghost | 31.430 s, faster than author medal | `docs/V5_FINETUNE.md`, `docs/ALT_LINE_AUDIT_20261119.md` |
| Best agent lap ever recorded | 32.330 s, replayable input timeline | `save/a13_iqn_v2/best_runs/A13_32_330/A13_32_330.inputs`, `docs/RECONSTRUCT.md` |
| Platform | Linesight, real TrackMania Nations Forever as environment, IQN agent, progress-shaped reward | `docs/a13-project-report.md` |
| Algorithm | IQN, n_steps 3, prioritized replay alpha 0.2 / beta 1 / epsilon 2e-3, DDQN target, iqn_n 8, iqn_k 32, iqn_kappa 5e-3 | `config_files/config_v5_finetune.py`, `save/a13_iqn_v2/best_runs/A13_32_330/config.bak.py` |
| Network | 160x120 conv head, dense head on 27 + 3x40 + 4x5 + 4x4 + 1 = 173 float inputs, quantile embedding 64; 22 tensors, 3,559,837 parameters | `docs/RECONSTRUCT.md`, `save/a13_iqn_v2/best_runs/A13_32_330/config.bak.py` |
| Action space | 12 discrete actions, 50 ms per action (5 engine steps x 10 ms) | `config_files/config_v5_finetune.py`, `docs/WR_RUNBOOK.md` |
| Reward core | +0.01 per m along centerline, -0.0012 per ms, finish +3.0, off-track -6.0, brake tax -0.05 in zones 5050 to 5450 in later recipes | `config_files/config_v5_finetune.py` |
| Discount | gamma 0.999 until 1.5M frames, then 1.0 from 2.5M frames | `config_files/config_v5_finetune.py` |
| Batch / buffer | batch 512; optimizer Adam, weight decay / LR 1/50, betas 0.9 / 0.999, epsilon 1e-4; fp32 (use_amp False) | `config_files/config_v5_finetune.py` |
| Hardware / stack | one Windows PC, GTX 1660 SUPER, two game collectors; Python 3.11, torch 2.1.2+cu121 | `docs/a13-project-report.md`, `docs/RECONSTRUCT.md` |

A distinction that matters for the whole story: the 32.330 s lap is a recorded input timeline from one checkpoint, while the saved 18:20 policy is a distribution that normally runs 36.5 to 43.2 s at a mean near 39.9 s. The project report states this explicitly, and the SWA evaluation later reproduced it: the record-moment weights could produce a rare 32.7 s lap but only 2 finishes in 20 greedy line starts. [measured]

---

## 1. v1: the first lineage (November 7 to 8, 2026)

### Why it was started

The earliest training logs show short probe runs named `a13_probe2`, `a13_probe3` and `a13_probe4` on 2026-11-07, followed by the first `a13_iqn_v1` run on 2026-11-08 03:56:47. The goal was to get an IQN agent to drive A13 at all under the stock Linesight reward and curriculum. [measured from `logs/train_20261107_210605.log`, `train_20261107_211036.log`, `train_20261107_211630.log`, `train_20261108_035647.log`]

### Recipe and numbers

No v1 config file survives in `config_files/config_archive/`; `save/a13_iqn_v1/` contains only `weights1.torch`, `weights2.torch`, `optimizer1.torch`, `scaler.torch` and `accumulated_stats.joblib`, with no `config.bak.py` and no `best_runs/`. What can be read from the surviving TensorBoard stream `tensorboard/a13_iqn_v1/`: 96 scalar tags, 1134 `race_time_ratio_A13` samples ending at step 277,147 with value 2.671, `explo_race_time_trained_A13` at 300,000 ms throughout, `mean_action_gap_A13` from 0.085 early to 0.017 late, and `alltime_min_ms_A13` at 300,000 ms. [measured from TB, read only]

### What happened

Every recorded lap sat at the 300,000 ms cutoff, so the 300,000 ms `alltime_min_ms` value is a cutoff artifact, not a lap. [measured] The action gap fell from about 0.085 to 0.017, which is consistent with a policy that had settled without learning to finish. [inference]

### Why it was stopped or superseded

v1 was replaced by v2 within roughly a day: the first `a13_iqn_v2` run starts in `logs/train_20261108_214547.log` at 21:45:47 on 2026-11-08. No v1 checkpoint, line or finish survives in the deliverable chain. [measured]

### What was learned

The first lineage established that the stock setup did not produce a finish on A13 within this short window. The later pipeline work in v2 (Section 2) attacked specific causes rather than hyperparameters: finish geometry, reward attribution, assisted-action attribution, corridor and failure cost. The v1 episode is recorded in the project archive as part of the pre-fix era, with no measured lap to its name. [inference]

---

## 2. v2: the winning run and the frozen deliverable (November 8 to 12, 2026)

### Why it was started

v2 was the first sustained lineage on A13. Its purpose was to train a lap from the start line under the (then current) reward and curriculum, with a full-track curriculum ladder so that the value function would see the whole map. [inference from `docs/a13-project-report.md` and the config comments]

### Exact recipe

From `save/a13_iqn_v2/best_runs/A13_32_330/config.bak.py` (config at the record moment) and `config_files/config_v2_eval.py` / `config_files/config_v6.py` (same lineage under current code):

| Knob | Value |
|---|---|
| Run / line | `a13_iqn_v2`, `maps/A13-Race_0.5m_cl_ext3.npy` at the record moment |
| Action timing | 5 engine steps per action, 10 ms per step, 50 ms per action |
| Race / no-VCP cutoffs | 120,000 ms; 2,000 ms no-VCP, 5,000 ms in the final zone |
| Launch assist | enabled, max 40 actions at under 2.0 m/s |
| First-action perturbation | key absent in the record config; current-code shim sets 0.0 |
| Buffer tiers | 50k / learn at 20k at 0 frames; 100k / 75k at 2.5M; 200k / 150k at 3.5M (scaled by `global_schedule_speed = 0.5`) |
| Memories reused | 32 times before discard, with a 4x batch-size accounting |
| Epsilon knots | 0:1, 50k:1, 300k:0.1, 1.3M:0.45, 1.65M:0.30, 2.65M:0.05, 3.5M:0.03, 8.5M:0.12, 10M:0.06, 12M:0.03 |
| LR knots | 0:1e-3, 1.5M:5e-5, 6M:5e-5, 10M:5e-5, 12M:1e-5, 12.9M:1e-6, 13.9M:3e-6, 15.5M:5e-6 |
| Gamma | 0.999 to 1.5M, then 1.0 at 2.5M |
| Curriculum | enabled, 10 m spacing, cap 320 states, 35 percent line starts, frontier 32 zones, frontier fraction 0.5, capture at 5 m speed and 50 m first capture, 50 m finish margin |
| Final straight | platform center x 368, half width 18 (350 to 386) |
| Reward additions | finish +3.0, off-track -6.0, takeoff shaping `True`, airborne +0.02 per frame in the final section, brake tax -0.05 in zones 5050 to 5450; no lateral penalty, no final-speed reward, no policy-head freeze |

[measured from the config files listed above]

An early incident: the first v2 night ran with fp16 AMP, and the GradScaler collapsed to 7e-9, skipping every step for roughly 7 hours while the log kept printing batch lines. `use_amp` was set to False; fp32 was also faster on this GPU (350 ms versus 579 ms for a 512x8 forward/backward). [measured from comments in `config_files/config_v5_finetune.py` and `config_files/config_v6.py`]

### The pipeline fixes

| Phase | Defect found | Fix | Evidence |
|---|---|---|---|
| A | Finish credited 241 m beyond the arch, paying a phantom +2.41 | finish bound to the map's own checkpoint at zone 5872, arclength 2931.6 m | `docs/a13-project-report.md`, `scripts/test_finish_geometry.py` (7 tests) |
| A | Action reward charged one frame late | reward charged on the transition the action caused | `scripts/test_reward_attribution.py` (10 tests) |
| A | Anti-stall assist rewrote the action but not the training signal | assisted transitions excluded from the buffer | `scripts/test_launch_assist.py` (7 tests) |
| D1 | Fixed corridor box around x 370 had the real wall inside it; right edge followed neither line nor racing line | left edge held at the measured barrier x 356, right edge follows the line with a 14 m margin | `docs/a13-project-report.md`, `config_files/config_v5_finetune.py` |
| E | No-VCP watchdog at 2 s carried no terminal penalty, so dying paid better than finishing | watchdog raised to 15 s | `docs/a13-project-report.md`, `scripts/test_failure_cost.py` (5 tests) |

The Phase E arithmetic is worth retaining: a clean 40 s lap over 2930 m nets `0.01x2930 - 0.0012x40000 + 3.0 = -15.7`; a death at zone 5453 after 33.9 s nets -13.5; a stall at zone 280 after 4 s nets -3.5. [measured, `docs/a13-project-report.md`]

The racing line itself was retargeted from ext4 to ext5 by moving the lateral coordinate toward the 32.330 s reference in zones 4400 to 5900 with a 200-zone blend, keeping height and along-track coordinates. Measured with the same weights: ext4 gave 6 finishes in 19 rollouts, 10 wall hits, 36.9 m/s mean in the boost; ext5 gave 6 finishes in 6 rollouts, zero wall hits, 41.8 m/s. [measured, `docs/a13-project-report.md`]

### What happened

| Event | Measurement | Source |
|---|---|---|
| Record lap | 32.330 s, driven 2026-11-11 03:59 by an earlier checkpoint under the older reward (airborne bonus on) | `docs/a13-project-report.md` |
| Record telemetry | 32,330 ms, turbo used 12 frames, 88.2 m/s at the arch, crossing at x 369.1 | `docs/a13-project-report.md` |
| All-time best scalar | `alltime_min_ms_A13 = 32330` at frame 9,995,051, never lowered through frame 13,425,433 | `tensorboard/a13_iqn_v2_3`, read only |
| Saved policy | 18 to 20 of 20 greedy line starts finish across five measurements (20/20 three times, 18/20 twice), laps 36.45 to 43.21 s, mean 39.8 to 40.0 s | `docs/a13-project-report.md`, `docs/RECONSTRUCT.md` |
| Total cost of reaching saved policy | 38.6 h, 12,943,947 frames, 619,419 learner batches | `docs/a13-project-report.md` |
| Three failed resumes from the 18:20 weights | Phase C LR 1.05e-6 to 1.52e-6 collapsed at 49 min, final 0/20; D1 stopped at 40 min, 16/20; E LR 1.05e-6 to 1.78e-6 collapsed at 70 min, 2/20 | `docs/a13-project-report.md`, `logs/a13_training_archive_20261119.md` |
| Collapse mechanism | descent brake duty falls 36.7 to 38.7 percent then 15.0 then 6.5 percent; car flies the descent and lands 5 to 15 m off line; reward barely prices lateral error | `docs/a13-project-report.md` |
| Gradient diagnostics | raw gradient about 300x the norm clip; value clip 1000 is dead code because norm clip bounds total at 30; 98.3 percent of gradient in shared trunk, driven by value loss | `docs/a13-project-report.md` |
| Speed profile of saved policy | descent 57.7 m/s with 48.8 percent brake, boost 41.4 m/s, final straight 40.3 m/s, versus reference 116.9 / 110.6 / 97.5 m/s; about 7.6 s total gap | `docs/a13-project-report.md` |

### Why it was stopped or abandoned

v2 was not retrained after the freezes. Every attempt to continue from the 18:20 weights degraded it within 40 to 70 minutes, and the replay buffer was never persisted, so a restart always rebuilt a narrow on-policy buffer. The folder `save/a13_iqn_v2` was declared the frozen deliverable and later preserved a second time as `save/_v2_best_PRESERVED_20261126`, with `SHA256SUMS.txt` listing 56 hashes. The preserved and live `best_runs/weights1.torch` both hash to `C28CB2CCDF4595F44060A8D2366EE0706BE51D120DFB7372D8AADC2F269969F8`, the `A13_32_330.inputs` in both locations hashes to `20973BEFE70B518DC7D74BEDBE896C31112A359BFFC5D1C76F5D9287071CFDBD`, and the 18:20 final weights in `save/a13_iqn_v2/weights1.torch` hash to `B84D70F8E3B0A611FDAC7B31F25F727587634E997277E840FBDCD20DAA82A0F7`. [measured by hashing files on disk]

### What was learned

The winning recipe is the one without post-record shaping: no lateral penalty, no final-speed reward, no policy-head freeze, no first-action perturbation, 2 s / 5 s cutoffs and a 40-action assist. A later audit confirmed the record config has none of the keys that all post-record lineages added. [measured, `docs/A13_FULL_AUDIT_REMEDIATION_20261126.md`] A competitive resume needs the value function to be refitted at a low rate and needs the learned replay distribution, neither of which the original run preserved. [inference]

---

## 3. v4: from scratch under the corrected code (November 12, 2026)

### Why it was started

The last v2 note states the hypothesis that had not been tested: every canary resumed from 18:20 weights fitted to the pre-Phase-A reward, so the first batches spent themselves correcting a value error. A run from scratch under the current code removes that variable. `a13_iqn_v4` was started with the 18:20 policy untouched. [measured, `docs/a13-project-report.md`]

### Recipe and numbers

`config_files/config_archive/config_v4_20261112_1822_final.py` and `save/a13_iqn_v4/config.bak.py` include: `first_action_perturbation_probability = 0.0`, 50k / 20k then 100k / 75k then 200k / 150k buffers, LR 5e-5 at 10M and 1e-5 at 12M with the 1e-6 / 3e-6 / 5e-6 tail, same gamma, n_steps and network as v2. Normal ext5 route, A13 only. [measured]

### What happened

| Metric | Measurement | Source |
|---|---|---|
| Started | 2026-11-12 10:07 | `docs/WR_RUNBOOK.md` |
| First arch / first lap | 2.8 h / 3.4 h into the run | `docs/WR_RUNBOOK.md` |
| Collapse and recovery | collapsed once at 2.45M frames, recovered when its buffer doubled | `docs/WR_RUNBOOK.md` |
| Endpoint | about 3.25M frames, 8.24 h, 859 exploration and 179 evaluation finishes, furthest zone 5860 of 5872 | `logs/a13_training_archive_20261119.md` |
| Endpoint, second measurement | 2,987,000 frames and 7.48 h, best lap 40.950 s | `docs/WR_V2_PERFORMANCE_REPORT_20261116.md` |
| All-time line-start best | 40,950 ms at frame 2,337,741 | `tensorboard/a13_iqn_v4`, read only |
| Finish-rate ramp | 0 percent before 1.25M; 1.9 percent at 1.25 to 1.5M; 4.6 percent at 1.5 to 1.75M; 24.5 percent at 1.75 to 2.0M; about 34 percent at 2.0 to 2.5M; 46.9 percent at 2.75 to 3.0M | `docs/WR_V2_PERFORMANCE_REPORT_20261116.md` |

`saved/a13_iqn_v4/best_runs` holds line-start input timelines including `A13_40_950`, `A13_43_100`, `A13_45_180` and slower laps, confirming 40.950 s as the best from-line lap. [measured from folder names]

### Why it was stopped

v4 was retained as the from-scratch control and baseline for the shortcut experiments. It was not pushed further; the machine was handed to the WR lineage. [inference from `docs/WR_RUNBOOK.md`]

### What was learned

From scratch, the corrected code could learn the full normal route and finish reliably. At matched 2.99M frames v4 had 706 exploration and 150 evaluation finishes, while WR v2 had 7 and 2. Route and behavior, not GPU throughput, were the variables. [measured, `logs/a13_training_archive_20261119.md`] This became the control against which both WR lines failed.

---

## 4. WR v1: the Axell 26.400 s world-record line (November 14 to 15, 2026)

### Why it was started

The WR runbook targets the 26.400 s world record because it is 6 s faster than the 32.330 s reference lap, and the agent tracked its own line four to eight times worse than the reference lap did (5.6 m versus 1.3 m mean lateral error in the loop). [measured, `docs/WR_RUNBOOK.md`]

### Line construction and recipe

`build_wr_line.py` builds the line from the ghost's own path, keeping recorded height because the shortcut jump is part of the route. Measured on 2026-11-12: 26.400 s, 265 records at 100 ms, 2163.9 m; 4,329 raw points and 5,349 loaded (20 preamble + 4,329 + 1,000 extrapolation); spacing 0.458 to 0.500 m with mean 0.500; finish zone index 4,348; checkpoint binding start 1.96 m at index 30, CP1 9.38 m at index 1320, finish 7.11 m at index 4361, tolerance 12.0 m; ghost-to-line mean 0.168 m, max 1.416 m at record 222; zero sharp reversals. [measured, `docs/WR_RUNBOOK.md`]

The WR zone profile moves Great Ramp takeoff to 3200 to 3660, shortcut flight 3660 to 4080 with height 175.9 to 193.7 m and back to 168 m, landing 4080 to 4142, final sector and boost 4142 to 4348, takeoff seeds 3200 to 3660 at 10 percent, boost seeds 4142 to 4240 at 7 percent, health filter and gate from zone 4080. The brake-tax window 5050 to 5450 is beyond the WR finish and inert. [measured, `docs/WR_RUNBOOK.md`]

The run used `config_files/config_archive/config_wr_20261114_1740_run.py`, from scratch, 500k memories, first-action perturbation 1.0. [measured]

### What happened

The agent reached 3909 of 4348 zones, about 90 percent of the line, then stalled. Coverage topped out at 1944 m. There were zero finishes in the retained history. Endpoint about 11.66M frames and 28.0 h. [measured, `logs/a13_training_archive_20261119.md`, `docs/WR_V2_PERFORMANCE_REPORT_20261116.md`]

### Why it was stopped

The 26.400 s line required the agent to fly the Great Ramp into a landing it never found. It was put on hold in `save/a13_iqn_wr` and replaced by the ALT route. [measured, `docs/WR_RUNBOOK.md`, `docs/a13_training_archive_20261119.md`]

### What was learned

A faster line is not automatically a learnable line. The shortcut's airborne landing put the virtual checkpoints through the air, and the agent could not discover the flight under this reward and action cadence. [inference supported by `docs/WR_RUNBOOK.md`]

---

## 5. WR v2: the ALT Wirtual 28.080 s line (November 16 to 19, 2026)

### Why it was started

The first WR run stalled with no finishes. The second attempt used the 28.080 s alternate route because it is also a shortcut, hence faster than the author medal, but it keeps the car on the road. [measured, `docs/WR_RUNBOOK.md`]

### Exact recipe

| Item | Value | Source |
|---|---|---|
| Ghost / line | `ghosts/A13-Race_ALT_Wirtual_28.080.Replay.Gbx`, `maps/A13-Race_0.5m_cl_wr2.npy`, 2474 rows, 1236.0 m, finish zone 2493 | `docs/WR_RUNBOOK.md`, `docs/ALT_LINE_AUDIT_20261119.md` |
| Ghost data | 28.080 s, 311 records at 100 ms, 97 control events (Accelerate, Brake, SteerLeft, SteerRight), 1:1 with 12 discrete actions | `docs/ALT_LINE_AUDIT_20261119.md` |
| Config | `config_files/config_wr_v2.py`, `run_name = a13_iqn_wr_v2`, `scripts/test_wr_v2_config.py` with 9 tests | `docs/WR_RUNBOOK.md` |
| Start | 2026-11-16 15:50:22 | `docs/WR_V2_PERFORMANCE_REPORT_20261116.md` |
| Recipe | from scratch, no checkpoint; perturbation 1.0; two collectors; 10 m curriculum ladder; cap 900 states; 120,000 ms cutoff; `global_schedule_speed = 0.5` | `docs/WR_V2_PERFORMANCE_REPORT_20261116.md` |
| Buffer tiers | 50k / learn at 20k at 0 frames, 100k / 75k at 2.5M, 500k / 250k at 3.5M (nominal 5M and 7M scaled by 0.5) | `docs/WR_V2_PERFORMANCE_REPORT_20261116.md` |
| Zone profile | takeoff capture 1820 to 2020, spawn 1820 to 1955; boost capture 2150 to 2350, spawn 2150 to 2195; health and final straight from 2114 | `docs/WR_V2_PERFORMANCE_REPORT_20261116.md` |

### What happened

At 2 h 58 min: 1,471,268 frames, 597,655 memories, 33,460 batches, about 504,000 frames/hour, 2476 transitions learned per second, 0.199 s per batch, learner training 93.4 percent, GPU 92 percent. Loss 283.09 / held-out 281.24 (ratio 1.01), gradient total mean 1435 and median 1256, clip scale 0.031, TD error mean 0.048, priority mean 0.469, LR 5.299e-05 from 9.075e-04, epsilon 0.369, average Q minus start Q -6.87 / -6.95, mean action gap 0.0117. Zero finishes; coverage 759 of 1236 m (61 percent), furthest zone 1553 of 2493. [measured, `docs/WR_V2_PERFORMANCE_REPORT_20261116.md`]

Matched-frame comparison at 1,471,268 frames: v4 had 5 finishes with the first at 1,372,895 and 99.8 percent zone coverage; WR v1 final had 3909 of 4348 zones; action gaps were 0.0501 for v4 and 0.0182 for WR v1. [measured, same report]

The first finish came at 2,470,005 frames on 2026-11-16 21:24:39 at 48.970 s, the first evaluation finish at 2,488,364 frames at 47.790 s, and the fastest exploration lap at 2,643,891 frames on 21:50:24 at 46.170 s. None had `started_from_line = True`, so `is_new_alltime_best` rejected them: no `alltime_min_ms_A13` tag and no `best_runs` folder. [measured, `docs/WR_V2_PERFORMANCE_REPORT_20261116.md` addendum]

Finish rate by 500k-frame bins from 2.0M: 0.1, 0.9, 1.1, 1.7, 1.4 percent. At 12 h 12 min it had 5,515,739 frames, 56 exploration and 5 evaluation finishes, median finished lap 49.5 s, best still 46.170 s, loss down from 283 to 169 and action gap up from 0.012 to 0.045 while behavior stayed flat. Pre-collapse total was 6.69M frames, 14.13 h, 73 exploration and 12 evaluation finishes, best 46.170 s, mean 54.211 s, coverage 1186 of 1236 m (96 percent), 476 curriculum states and zero from-line finishes. [measured, `docs/WR_V2_PERFORMANCE_REPORT_20261116.md`, `logs/a13_training_archive_20261119.md`]

### Fix attempts and why they failed

The first fix plan assumed the 2026-11-17 05:05 snapshot was best and proposed restoring it with perturbation 0.0. It was superseded after a measured greedy comparison: 05:05 gave 0 finishes in 20 line starts with max zone 292 and median 92 (prefix amnesia), while 02:26 gave 0 in 20 with max zone 2057 and median near 1320. The 02:26 snapshot was restored. [measured, `docs/WR_V2_FIX_PLAN_20261118.md`, `docs/WR_V2_REWRITE_PLAN_20261118.md`]

Curriculum persistence was then implemented: `Curriculum.to_dict()` / `restore_from_dict()` encode zones, speeds, raw state bytes and selection counters; writes are atomic; each collector uses `save/<run>/curriculum_<n>.pkl`. It passed tests, but the restart still gave 0 of 7,886 exploration and 0 of 1,971 evaluation rollouts reaching a finish, with best progress zone 2218. Persistent ladders cannot restore the discarded 500k-transition replay buffer. [measured, `docs/WR_V2_REWRITE_PLAN_20261118.md`, `logs/a13_training_archive_20261119.md`]

The first-action perturbation was set to 0.0 as a configuration cleanup. The 12-way uniform first action picks the straight-ahead reference action with probability 1/12, and 11 of every 12 line starts depart from the reference before the value function applies. Disabling it did not rescue the run. [measured and inference, `docs/WR_V2_FIX_PLAN_20261118.md`, `logs/a13_training_archive_20261119.md`]

### Why it was abandoned

The ALT audit on 2026-11-19 records: no from-line finish ever observed; the ghost's 97 control events convert to `.inputs` but replayed 0 of 3 times through the 50 ms action cadence and diverged in the first seconds because some steering events are shorter than 50 ms; the persistent curriculum could not recover the replay history; the user's normal-route 31.430 s ghost was a stronger, already prepared fit. ALT was stopped, not deleted, archived at `save/a13_iqn_wr_v2`, and the fallback became v5. [measured, `docs/ALT_LINE_AUDIT_20261119.md`, `docs/WR_RUNBOOK.md`]

### What was learned

Coverage is not learning, loss down is not policy up, and seeded midline finishes do not prove a lap deliverable. A curriculum ladder is necessary but insufficient without the replay distribution. [inference from `logs/a13_training_archive_20261119.md`, section 10]

---

## 6. v5: the normal route from the user's 31.430 s ghost (November 19 to 26, 2026)

This section covers the longest arc: from-scratch launch, the healthy 34.240 s checkpoint, final-sector work, the lateral-penalty collapse, the speed/lateral regression, the full audit and restore, and the final erosion verdict.

### 6.1 Why it was started and how the line was built

ALT failed the user's condition for staying active, so the fallback was the normal-route line built from the user's 31.430 s PB ghost, faster than the 31.700 s author medal. The new lineage is `save/a13_iqn_v5`, line `maps/A13-Race_0.5m_cl_v5.npy`, installed by `scripts/install_v5_line.py` with `scripts/test_v5_line_install.py` (14 tests). [measured, `docs/V5_FINETUNE.md`, `docs/ALT_LINE_AUDIT_20261119.md`]

Installer gates: map UID `K27AW3HYV47qqqXentunIoUERu8` and name A13-Race; route starts at zones 19 to 30 and reaches at least 5862; zero backward zone steps; no jump over 100 zones; every record within 45.0 m of the ext5 line; race time 20 to 60 s and at most 32.330 s unless `--allow-slow`; built line right of x = 356; 6339 rows, finish zone 5872, ext5 height unchanged; mean ghost-to-line distance at most 2.0 m. The accepted build measures 0.15 m mean and 2.38 m max. An earlier x-only replacement was rejected at 3.39 m mean because 43.5 percent of ext5 rows run more than 45 degrees away from z. The zone-to-row mapping uses the 20-row preamble; the old `row = zone - 1` shifted features by 5.1 m mean and up to 10.5 m. [measured, `docs/V5_FINETUNE.md`]

### 6.2 Recipe

From `config_files/config_v5_finetune.py`: from scratch, no checkpoint, 500,000-memory buffer with learning after 250,000 memories, first-action perturbation 1.0, launch assist with 1,000,000 actions below 2.0 m/s, two collectors, A13 only, no ghost or overlay drawn in frames, reward and corridor unchanged from the healthy recipe. Buffer tiers use `global_schedule_speed = 0.5`. [measured]

Two early crashes in the pre-v5 WR lineage: on 2026-11-12 21:59:52 an int64 `gather()` error because the perturbation stored a Python int action (fixed in `fast_collate_cpu`), resumed 22:40:28; on 2026-11-13 03:02:49 a TensorBoard worker `FileNotFoundError` killed the learner at 862k memories (fixed by `SafeSummaryWriter`, which opens a fresh event file instead of dying). [measured, `docs/WR_RUNBOOK.md`]

The v5 lineage run starts at 2026-11-19 00:12:50 with trainer PID 23700 and games 5152 / 23944; 37k+ memories at the last sample, two curricula just over 25 KB, zero tracebacks. [measured, `logs/a13_training_archive_20261119.md`]

### 6.3 The healthy 19 November checkpoint

`save/a13_iqn_v5_backup_20261119_finalseed` holds frame 7,507,046 with a 34.240 s line-start lap, stored as `best_runs/A13_34_240`; exploration finish rate 37 to 58 percent at 7.5 to 8.0M frames. The TensorBoard stream `a13_iqn_v5_2` records `alltime_min_ms_A13 = 34240` at frame 6,806,606. This is the best v5 line-start result of the whole project. [measured]

### 6.4 Final-sector audit and the first fix attempts (November 19)

Twenty greedy line starts in `logs/telemetry_v5_before_fix.jsonl`: 1 of 20 crossed the arch, at 107.76 s and 0.387 m/s; 2 of 20 reached zone 5800+; 14 of 20 failed before zone 5400; 1 off-track termination at zone 5452. The agent arrived at about 34 m/s, braked, steered from x about 379.6 to x about 357.5 and sat at the left barrier at 0.3 to 0.5 m/s, 11.9 m from the finish centre. The physical left barrier is x 354.1 to 356.5, so x 357.5 is inside the corridor: this is a wall stall, not a corridor violation. The 31.430 s ghost holds 118.2 to 140.8 m/s from zone 5000 to the arch while staying near x 368. [measured, `docs/V5_FINAL_SECTOR_AUDIT_20261119.md`]

The final-sector plan rejected "increase the brake penalty now" because the reference lap brakes heavily from zone 5680 as part of its finishing technique and the tax was deliberately moved to 5050 to 5450. The first intervention was reward-invariant: final-corner seed states, zones 5750 to 5872 at 20 percent, spawn 5750 to 5770, spacing 1 (the `finish_margin_zones = 50` rule effectively limits captures to 5750 to 5771). [measured, `docs/V5_FINAL_SECTOR_PLAN_20261119.md`]

The seed span failed: by the 03:00 hourly check on 2026-11-20 it had a 17.4 percent finish rate and 62.2 percent of non-finishes still stalling in zones 5820 to 5860, worse than the 58.9 percent pre-change baseline. The failed state was preserved at `save/a13_iqn_v5_backup_20261120_finalseed_failed`. [measured, `docs/V5_LATERAL_FIX_20261120.md`]

### 6.5 Graded lateral penalty and the value-target shock (November 20)

The pre-seed weights and config were restored, and a graded lateral penalty was added: `engineered_lateral_penalty_schedule = [(0, -0.002)]`, zones 5450 to 5872, 4 m deadband, on `state_float[62]` (car-frame lateral offset to the next look-ahead zone centre). Sizing: an 8 m offset costs 0.002 x 4 x 211 = -1.688 over the final 422 m at about 40 m/s; a 15 m offset about -4.6, still below the -6 off-track cliff. The brake tax at -0.05 in 5050 to 5450 and the corridor were unchanged. `scripts/test_lateral_penalty.py` has 7 tests. [measured, `docs/V5_LATERAL_FIX_20261120.md`]

Two resumes collapsed. The 03:20 attempt reached 38.5 percent exploration then exited unlogged with best 33.91 s. The 20:03 relaunch gave hour 1 at 524 of 932 = 56.2 percent exploration, hour 2 at 31 of 376 = 8.2 percent, evaluation 8 of 94 = 8.5 percent. Final-sector stalls improved from 29.1 to 16.9 percent and brake duty stayed healthy at 0.136 to 0.170, so the brake tax was not the cause. [measured, `docs/V5_LATERAL_RESUME_FIX_20261120.md`]

Root cause: the reward change moved the value target, but the restored value net was refit far too fast. Resume frame 8,131,347 sits between the 7.5M knot (1e-5) and the 10M knot (5e-5), giving LR `1e-5 x exp(ln(5) x (8.131-7.5)/2.5) = 1.5e-5`, rising to 3.2e-5 by 9.3M. The protective 12.9M knot was about 4.8M frames away and never fired. That is 15 to 30 times the intended 1e-6 recovery rate. V-head gradients grew 2.8x while the A-head stayed flat; loss and TD kept falling while finish rate collapsed. The 03:20 attempt at half the LR collapsed slower and shallower. [measured and inference, `docs/V5_LATERAL_RESUME_FIX_20261120.md`]

The fix pinned LR to 1e-6 at 7.5M and 9.6M, 3e-6 at 10.5M, 5e-6 at 12M and 15.5M, and armed `policy_head_freeze_batches = 5000`. All three config files were byte-identical at a hash recorded as beginning `3F14BF77` in the remediation note (only the prefix is written in that source). The regressed state went to `save/a13_iqn_v5_backup_20261120_2201_regressed`. [measured]

### 6.6 Training Mode and the speed/lateral regression (November 25)

`train_mode/TRAINING_MODE.md` and `docs/TRAINING_MODE_PLAN_20261125.md` define a 2-hour scheduled check, degraded rules, a REVIEW state machine, one-shot Telegram alerts for laps under 32.330 s and 31.430 s, and an audit/replan/restart loop. The degraded rule in the plan: explo below 0.45 and eval below 0.40, or final stalls above 0.45, or brake duty outside 0.06 to 0.35, or loss/test above 1.5, or action gap below 0.12, or best lap above 34.000 s with no 2 h improvement. Two consecutive degraded checks enter REVIEW. [measured]

The 2026-11-25 remediation acted on a user complaint that the agent did not prioritize speed and wiggled into the wall on speed rails. It set `final_speed_reward_as_if_duration_s = 1.0` and raised the lateral penalty coefficient from -0.002 to -0.005. Snapshot `save/a13_iqn_v5_backup_20261121_REVIEW_speedrail_wiggle`, new `scripts/test_speed_final_sector.py`. [measured, `docs/TRAINING_MODE_REMEDIATION_PLAN_20261125.md`]

The Training Mode checks around this period, from `train_mode/checks.jsonl` [measured]:

| Time (UTC) | Mode | Best lap s | Explo / eval finish | Final stalls 5820 to 5860 | Brake 5050 to 5450 | Loss/test | Action gap | Frames |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2026-11-25 19:00 | TRAINING | 34.26 | 0.421 / 0.455 | 0.167 | 0.080 | 0.944 | 0.046 | 10,427,618 |
| 2026-11-25 20:03 | REVIEW | 34.26 | 0.366 / 0.393 | 0.153 | 0.087 | 0.992 | 0.092 | 10,822,931 |
| 2026-11-25 21:00 | REVIEW | 34.21 | 0.294 / 0.315 | 0.132 | 0.101 | 0.952 | 0.099 | 11,447,394 |
| 2026-11-25 23:00 | REVIEW | 34.21 | 0.261 / 0.266 | 0.168 | 0.106 | 1.077 | 0.087 | 12,098,843 |
| 2026-11-26 01:00 | REVIEW | 34.21 | 0.234 / 0.235 | 0.247 | 0.107 | 0.911 | 0.156 | 12,736,137 |

### 6.7 Full audit and restore of the healthy recipe (November 26, morning)

The audit brief records the state: run resumed 2026-11-25 18:02 from frame 8,131,347, best 34.21 s this run, finish explo 0.234 / eval 0.235, stalls 0.247, brake 0.107, loss/test 0.911, gap 0.156, TD 0.109; failure mass zone 5800 at 39 percent, 5700 at 24 percent, average failure zone 5041, max 5862. [measured, `docs/A13_FULL_AUDIT_BRIEF_20261126.md`]

The decisive math: the lateral penalty is per frame, so on the two recorded final-sector trajectories it sums to 21.17 and 27.85 against a +3.0 finish bonus. A slow off-line finish is net-negative. The final-speed term is `0.01 x (|v_i| - |v_i-1|)` on every frame with forward speed, which telescopes to a boundary term of about +1 on a line start and cannot price the 34 m/s versus 120 m/s gap. The 1,000,000-action assist overrides brake or steer in 74 and 146 assisted frames on those two trajectories, and assisted transitions are skipped by the buffer, so the policy gets no recovery signal. The assist alone is not sufficient, because the healthy 19 Nov recipe already had it. [measured and inference, `docs/A13_FULL_AUDIT_REMEDIATION_20261126.md`]

Verified config diff, v2 record versus v5 live: v2 had no final lateral penalty, corridor x 368 +/- 18, no-VCP 2 s and final 5 s, assist 40 actions, no first-action perturbation, curriculum cap 320, memory 200k/150k, LR 5e-5 / 1e-5 at 10M / 12M, no policy freeze, no final-speed reward, takeoff shaping True, airborne 0.02 and line ext3. [measured, `docs/A13_FULL_AUDIT_BRIEF_20261126.md`]

The validated remediation restored the 19 Nov recipe exactly: `final_speed_reward_as_if_duration_s = 0`, lateral penalty `[(0, 0.0)]` with deadband 8.0, `policy_head_freeze_batches = 0`, LR 10M 5e-5 / 12M 1e-5 with the 12.9M to 15.5M tail. All three config files were byte-identical at hash `05E4C65B8FAA360EA816465D4F0F095423C843ED339FDFFDB77FD89FFCB5C0CB`. Seven checkpoint files were restored from the 19 Nov backup; red-green tests failed before and passed after, full suite 25 of 25. The failed run stayed at `save/a13_iqn_v5_backup_20261126_0208_REVIEW_slow_wall`. Training restarted 02:35 local with trainer 18100 and log `logs/train_20261126_023509.log`; the canary showed 41 of 107 exploration finishes (38.3 percent), 10 of 26 evaluation (38.5 percent), best 34.26 s exploration / 34.90 s evaluation, live LR about 1.05e-5. [measured, `docs/A13_FULL_AUDIT_REMEDIATION_20261126.md`]

### 6.8 Second REVIEW, erosion verdict and failed falsification (November 26, afternoon)

A healthy check at 13:00 UTC (frame 8,422,686) gave explo 0.443, eval 0.437, stalls 0.167, TD 0.515. The next checks degraded: 15:01 explo 0.324, gap 0.085; 17:00 explo 0.298, stalls 0.324, gap 0.051; two consecutive degraded checks put the mode into REVIEW. [measured, `train_mode/checks.jsonl`, `docs/A13_REVIEW_REMEDIATION_20261126_1800.md`]

Onset was pinned to about 8.50M frames: 250k-bin exploration finish fell 0.596 to 0.288 to 0.145 across 8.45 to 8.60M while the share of failures reaching zone 5700+ rose 0.177 to 0.414 to 0.671. What changed at onset was the epsilon knot `(8_500_000, 0.12)` (TB epsilon 0.119), the replay buffer reaching 500k (63k at 7.97M, 458k at 8.42M) and an off-track spike of 115 versus a typical 12 to 30. There was no config edit, no curriculum rebuild and no traceback. Final-sector stall share rose from 0.082 at 8.65M to 0.706 at 9.65M; IQN quantile std fell 0.26 to 0.15 and TD 0.515 to 0.177 while loss/test fell to 0.645. Advantage-head cosine similarity between 19 Nov and endstall was 0.924 and 0.851 over 74,515 extra batches, versus 0.9983 in the 2026-11-12 collapse. Best lap never improved below 34.17 s. [measured, `docs/A13_REVIEW_REMEDIATION_20261126_1800.md`]

Counter-evidence was recorded honestly: v2 carried the same 8.5M epsilon knot and LR knots, dipped to 0.012 finish at 8.8M and recovered to 0.701 and 32.32 s by 9.995M. v5 was stopped 80k frames short of 10M, so a v5 recovery past 9.92M under healthy LR was never observed. [measured, same file]

The decision was to hold the known-good 19 Nov checkpoint and make no config edits. The user then authorized a continuation as falsification test 1, run off the deliverable from the preserved endstall snapshot at frame 9,951,614. The pre-registered gate required frames at least 10,500,000, explo finish at least 0.45, final stalls at most 0.25 and best lap under 34.17 s. It failed at frame 10,827,485: explo 0.097, stalls 0.687, best 34.54 s. Training was stopped, the schedule disabled, the segment preserved at `save/a13_iqn_v5_backup_20261126_1900_falsification_fail`, and live weights restored byte-for-byte from the 19 Nov backup. The erosion verdict stood: continued training from the 19 Nov checkpoint could not be recovered by running longer. [measured, `docs/A13_REVIEW_REMEDIATION_20261126_1800.md`]

### 6.9 Why v5 was abandoned

Two shaping attempts (speed/lateral on 2026-11-25, and the earlier lateral penalty) regressed; no config knob had evidence support; the falsification run failed; and the best v5 line-start lap remained 34.240 s. [measured, `docs/A13_V2_SWA_PUSH_PLAN_20261126.md`]

### 6.10 What was learned

The healthy v5 lineage was a real 34.240 s agent, but every continuation eroded it. Loss, TD and quantile spread can all fall while behavior gets worse, so evaluation return and line-start finish rate are the metrics that matter. [inference supported by `docs/A13_REVIEW_REMEDIATION_20261126_1800.md`]

---

## 7. v6: v2 weights on the v5 line (November 26, 2026)

### Why it was started

After the v5 erosion verdict, the next cheapest hypothesis was a cross: put the winning v2 weights on the stronger v5 line, keeping the v2 recipe. The alternative, continuing v2 final weights on its own line, had already collapsed three times in 40 to 70 minutes and its replay buffer was never persisted. [measured and inference, `docs/A13_V2_SWA_PUSH_PLAN_20261126.md`, `docs/WR_RUNBOOK.md`]

### Recipe

`config_files/config_v6.py` sets `run_name = a13_iqn_v6` and the v2-style recipe with compatibility shims: cutoffs 2 s / 5 s, assist 40 actions, curriculum cap 320, buffer 200k / 150k, memories reused 32, LR 5e-5 at 10M and 1e-5 at 12M, corridor 368 +/- 18, `first_action_perturbation_probability = 0.0`, `takeoff_shaping_enabled = False`, airborne neutralized, lateral penalty zero, freeze zero, final-speed reward zero, snapshot 900 s / 24 kept; map cycle uses `A13-Race_0.5m_cl_v5.npy`. [measured]

A short `a13_iqn_v2_continue` run also appears in `logs/train_20261126_211345.log` (snapshot rotator at 21:13), followed by the v6 run in `logs/train_20261126_215011.log` (snapshot rotator at 21:50). [measured]

### What happened and why it stopped

`train_mode/v6_decision.json` records status `FAILED_DEGRADED`, started 2026-11-26 20:56:52 UTC, best lap 42.2 s, `beat_v2 = false`, `beat_ghost = false`, reasons "finish rates low (explo=0.251, eval=0.259)" and "mean action gap < 0.12 (0.110)", snapshot `save/a13_iqn_v6_20261126_221435_degraded_review`, elapsed 75.2 minutes at 455,154 frames (past the 300k warm-up). The watchdog self-terminated before writing its own terminal decision, and the note explains the reconstruction. [measured]

In `train_mode/checks.jsonl`, the v6 segment shows best lap 42.2 s from 21:00 onward, explo finishing around 0.18 to 0.26, eval 0.176 to 0.268, final stalls 0.041 to 0.224, brake duty 0.044 to 0.147, action gaps 0.073 to 0.332 and TD error 1.192 to 0.663. A 30-rollout greedy hunt in `logs/telemetry/hunt_a13_iqn_v6_30.jsonl` gave 6 finishes and a best lap of 43.65 s (computed from telemetry rows on disk). [measured]

### What was learned

Changing the line under a trained value function is the same class of mistake as changing the reward under it: the policy has to be refitted, and the buffer is empty at resume. v6 was abandoned as a route to a sub-32 s lap. [inference]

### The SWA push after v6

The 2026-11-26 19:35 UTC SWA plan proposed stochastic weight averaging over the winning v2 trajectory, selected by evaluated lap time: five snapshots around the 04:43 record, SWA over those five, SWA over all 11 snapshots, EMA-weighted SWA, the record-moment best-run weights and the 18:20 final weights as control, each evaluated with 24 line starts under the v2 record config (2 s / 5 s cutoffs, assist 40, ext3 line, corridor 368 +/- 18). Candidates were built into `save/_swa_candidates/`. [measured, `docs/A13_V2_SWA_PUSH_PLAN_20261126.md`]

Greedy evaluations actually stored in `logs/telemetry/` gave (computed from JSONL rows on disk, best = minimum last-row `t_ms` of finished line-start rollouts):

| Candidate | Rollouts | Finishes | Best lap s |
|---|---:|---:|---:|
| best_runs (record-moment weights) | 20 | 2 | 32.70 |
| live_control (18:20 final weights) | 20 | 10 | 35.80 |
| swa_all_snapshots | 20 | 14 | 36.40 |
| swa_ema_record | 20 | 13 | 35.55 |
| swa_record_window | 20 | 12 | 36.25 |
| best_runs, extended hunt | 200 | 24 | 32.80 |

No candidate produced an evaluated best lap below 32.330 s, so the promotion condition in the SWA plan was not met. The record-moment weights can still produce a rare 32.7 s lap, which is consistent with the project report's distinction between the record timeline and the saved policy distribution. [measured and inference]

One source discrepancy is worth flagging: `docs/a13-project-report.md` dates the 32.330 s lap to 2026-11-11 03:59, while `docs/A13_FULL_AUDIT_REMEDIATION_20261126.md` and the SWA plan refer to a 2026-11-12 04:43 record. Both are reported as written, and this document does not resolve which timestamp is authoritative. [measured from conflicting sources]

---

## 8. The 2026-11-26/27 resume experiments: LR pin 1e-6, then 3e-6, then replay-reuse N=8

All four segments below reuse the v5 lineage and the healthy 19 Nov checkpoint lineage. Segment identification is inferred from config comments, watchdog log timestamps and `train_mode/state.json`; those lines are marked [inference] where no file states the mapping outright.

### 8.1 Resume A: LR pinned at 1e-6

`config_files/config_v5_resume.py` pins LR at 1e-6 at 7.5M and 8.0M, 3e-6 at 8.5M, then 1e-5 at 10M and 12M. Its comment records: the healthy 19 Nov checkpoint is at frame 7,507,046; the unchanged schedule would take LR from 1e-5 at resume to 5e-5 by 10M; two such healthy-LR resumes eroded (finish 0.44 to 0.10, stalls 0.17 to 0.69), so the repair is to pin LR across the resume and replay-refill window and ramp only to 1e-5. [measured]

The segment starts in `logs/train_20261126_233052.log` and `logs/watchdog_20261126_233052.log`. [measured] It was stable: `train_mode/checks.jsonl` at 2026-11-27 01:01 UTC reports best lap 33.92 s, explo 0.390, eval 0.355, stalls 0.160, brake 0.079, loss/test 0.904, gap 0.124/0.158, frames 8,648,543, then at 02:18 the mode moved to REVIEW with best lap 33.92 s and explo 0.398. The state was preserved at `save/a13_iqn_v5_resume_final_20261127_031808`, whose `best_runs/` folder is empty. [measured]

**Important qualification about the 33.92 s lap.** It is the minimum of finished race times reported by the 2-hour checker, not a line-start record. The on-disk `alltime_min_ms_A13` for the healthy 19 Nov v5 lineage stayed at 34,240 ms (TB `a13_iqn_v5_2`, frame 6,806,606), and the 19 Nov `best_runs/A13_34_240` is the best line-start lap folder. The 33.92 s lap was a curriculum-start lap. [caller, cross-checked against `train_mode/checks.jsonl`, TB and `is_new_alltime_best` in `trackmania_rl/utilities.py`: the function only accepts laps with `started_from_line = True` and `race_finished = True`; it is a post-record working-tree addition, so older TB scalars should be read with care]

A nuance worth recording: the later TB stream `a13_iqn_v5_3` contains an `alltime_min_ms_A13` minimum of 34,040 ms at frame 9,569,293, lower than 34,240. This document cannot attribute that scalar to a confirmed line start from the surviving files, so it is not treated as a line-start record. [measured value, interpretation unverified]

### 8.2 Resume B: the higher-LR dose

The comment in `config_files/config_v5_stable.py` describes a dose response from the two resumes: Resume A at LR 1e-6 to 4.72e-6 was stable and took best lap 34.62 to 33.92 s; Resume B at LR 4.99e-6 to 1e-5 degraded, with finish 0.318 to 0.195, stalls 0.108 to 0.386, action gap 0.173 to 0.088 and loss/TD falling. The conclusion in the comment: the 10M knot is not a discrete trigger; sustained dose above about 7e-6 is. [measured from the config comment]

The corresponding checks from `train_mode/checks.jsonl`: 2026-11-27 11:01, best 34.07 s, explo 0.318, eval 0.310, stalls 0.108, brake 0.253, gap 0.173, frames 9,650,485; 15:01, explo 0.195, eval 0.188, stalls 0.386, gap 0.088, frames 11,083,918. State preserved at `save/a13_iqn_v5_degraded_segment_20261127_161302`. [measured]

### 8.3 Resume C: LR capped at 3e-6

`config_files/config_v5_stable.py` caps LR at 3e-6 from 7M through 12M with a 2e-6 tail at 12.9M, 13.9M and 15.5M, byte-identical to `config.py` apart from that schedule. [measured] The run appears in `logs/watchdog_20261127_163215.log`. Checks at 17:01 show best 34.37 s, explo 0.302, brake 0.280, stalls 0.106; at 21:02 explo 0.209, eval 0.173, stalls 0.309, mode REVIEW. [measured] `save/a13_iqn_v5_stable_eroded_20261127_222609` preserves the eroded segment. [measured]

### 8.4 Resume D: replay-reuse N=8 with LR still pinned at 3e-6

`config_files/config_v5_replay.py` changes `number_times_single_memory_is_used_before_discard` from 32 to 8. Its comment states the rationale: with N=32 and the 4x batch-size accounting in `learner_process.py:619-623`, each stored transition gets about 24 real gradient samples once the 500k buffer is full; erosion onset at 8.50M coincided with the buffer reaching 500k and the beta 4 to 1 switch; cutting N to 8 gives about 6 samples per generated frame, removing 75 percent of the optimization dose. LR stays pinned at 3e-6. Everything else is byte-identical to `config_v5_stable.py`, and the knob is set at launch only because the learner would desync offset if it changed mid-run. [measured]

`scripts/test_v5_replay_fix.py` pins: N equals 8, LR at frames 9.0M, 9.65M, 10M, 11M, 11.5M, 13M and 15.5M never exceeds 5e-6, `run_name` stays `a13_iqn_v5`, the three frozen deliverable config files keep hash `05E4C65B8FAA360EA816465D4F0F095423C843ED339FDFFDB77FD89FFCB5C0CB`, and only the reuse knob differs from the stable config. [measured]

This segment starts at `train_mode/state.json` timestamp 2026-11-27 21:36:28 UTC (watchdog `logs/watchdog_20261127_223628.log`, local clock). [measured, run-to-config mapping is inference from timestamps and the file set] The final two checks show best lap 34.37 s, explo 0.327 then 0.329, eval 0.333 then 0.336, stalls 0.109 then 0.110, brake 0.196, loss/test 1.046 and action gap 0.437 then 0.062, both degraded. `train_mode/state.json` ends with `enabled = false`, mode TRAINING, `consecutive_degraded = 1`, `last_degraded = 2026-11-27T23:02:18.941015Z`, and reasons "finish rates low (explo=0.329, eval=0.336)" and "mean action gap < 0.12". [measured]

### 8.5 What the resume experiments established

Dose, not a single knot, drives the erosion: low LR (1e-6 to about 4.72e-6) held a 33.92 s curriculum-start lap together, while 4.99e-6 to 1e-5 degraded it; capping LR at 3e-6 and then cutting replay reuse to N=8 did not produce a line-start lap under 34.240 s. No resume reached the 31.430 s target or the 32.330 s agent record. [measured and inference]

---

## 9. Where it ended

| Question | Answer | Evidence |
|---|---|---|
| Best agent lap ever | 32.330 s, a replayable input timeline from `save/a13_iqn_v2/best_runs/A13_32_330/`, not the saved policy's typical lap | `docs/RECONSTRUCT.md`, `tensorboard/a13_iqn_v2_3` |
| Best saved-policy distribution | 18 to 20 of 20 line starts finish, mean 39.9 s, best 36.45 s | `docs/a13-project-report.md` |
| Best v5 line-start lap | 34.240 s at frame 7,507,046, held in `save/a13_iqn_v5_backup_20261119_finalseed` | `docs/A13_REVIEW_REMEDIATION_20261126_1800.md`, TB `a13_iqn_v5_2` |
| Best v4 | 40.950 s | `tensorboard/a13_iqn_v4` |
| WR lines | zero from-line finishes | `docs/ALT_LINE_AUDIT_20261119.md` |
| Did any agent beat 31.430 s? | No. No agent beat 32.330 s either after the v2 record. | measured across all cited sources |
| Final run state | replay-reuse N=8 resume degraded at 2026-11-27 23:02 UTC; state.json enabled false; training stopped | `train_mode/state.json`, `train_mode/checks.jsonl` |
| Project state | frozen. `save/a13_iqn_v2` is the deliverable; v5 known-good is held at the 19 Nov checkpoint; v6 and the eroded segments are kept as evidence. No config edits after the REVIEW hold. | `docs/A13_REVIEW_REMEDIATION_20261126_1800.md`, `docs/A13_V2_SWA_PUSH_PLAN_20261126.md` |

The honest summary is that the project produced a reliable, sub-gold agent with one exceptional recorded lap, learned in detail why every continuation eroded it, and stopped without ever reaching the user's PB ghost time. [inference]

---

## 10. Media needed

The user must capture or create the following media. Put every file in the `media/` folder at the RL root, that is `C:\Users\eminha\Documents\Projects\RL\media\`. Keep the placeholder token in this document as the checklist item and replace it with the relative link once the file exists. Nothing in this section has been captured yet, and no capture command was executed while writing this read-only document.

| Placeholder | What to capture or create | How, and where to put it |
|---|---|---|
| `[SCREENSHOT: A13 track overview]` | In-game overview or map view of A13-Race showing the ramp, tube, descent, boost pads and final straight, ideally with zone labels | Launch TMNF windowed on `maps/A13-Race.Challenge.Gbx`, use the game's map view, capture a 16:9 PNG as `media/a13-track-overview.png` |
| `[VIDEO: 32.330 s lap replay from best_run/A13_32_330.inputs]` | The record lap replayed on screen with the in-game timer visible | As documented in `docs/RECONSTRUCT.md`: `python -u scripts\record_demo.py --replay save\a13_iqn_v2\best_runs\A13_32_330\A13_32_330.inputs --out logs\video\replay_32_330.mp4 --port 8480 --seconds 75`, then copy or move the result to `media/a13-32-330-replay.mp4`. An earlier recording is described at `logs/video/a13_record_32_330.mp4` (3000x1920, 30 fps, 70 s) in `docs/a13-project-report.md` |
| `[SCREENSHOT: telemetry comparison figure]` | The existing figure comparing reference, saved and collapsed policies | Copy `docs/figures/a13-telemetry-comparison.png` to `media/a13-telemetry-comparison.png`; it is rebuilt with `python scripts/make_figures.py` per `docs/a13-project-report.md` |
| `[SCREENSHOT: WR reference line]` | The world-record line figure | Copy `docs/figures/a13-wr-reference-line.png` to `media/a13-wr-reference-line.png`, or regenerate it from `docs/WR_RUNBOOK.md` |
| `[VIDEO: v5 wall stall, 107.76 s crawl]` | A replay from `logs/telemetry_v5_before_fix.jsonl` showing the final-sector stall at x about 357.5 and 0.387 m/s, to illustrate the failure mode | Replay one of the recorded rollouts through `scripts/telemetry_driver.py --replay <recorded inputs>`, screen-record it and save as `media/v5-final-sector-stall.mp4` |
| `[SCREENSHOT: v2 vs v5 config diff]` | A readable side-by-side of the v2 record config and the healthy v5 config, showing the absence of lateral penalty, final-speed reward and policy freeze | Render a table of `save/a13_iqn_v2/best_runs/A13_32_330/config.bak.py` versus `save/a13_iqn_v5/best_runs/A13_34_240/config.bak.py` and save as `media/v2-vs-v5-config.png` |
| `[SCREENSHOT: Training Mode check ladder]` | The tenure of the final degraded checks and the freeze state | Screenshot a plot of `train_mode/checks.jsonl` plus `train_mode/state.json`, save as `media/training-mode-final-checks.png` |
| `[IMAGE: ghost speed profile overlay]` | The 31.430 s ghost holding 118.2 to 140.8 m/s from zone 5000 to the arch, versus the v5 agent at 2 to 34 m/s | Plot the `logs/telemetry_v5_before_fix.jsonl` speed series against the ghost profile from `docs/V5_FINAL_SECTOR_AUDIT_20261119.md`; save as `media/final-sector-speed-profile.png` |
| `[SCREENSHOT: SWA candidate evaluation]` | The candidate finish-rate and best-lap table from Section 7 | Render the table as an image or screenshot of the telemetry summary, save as `media/swa-candidate-eval.png` |

The `media/` folder already exists at the RL root. Do not put these files in Downloads or in the user's personal folders.

---

## Sources

All of the following were read for this document, all relative to `trackmania/linesight/` except where noted:

- `docs/a13-project-report.md`, `docs/RECONSTRUCT.md`, `docs/WR_RUNBOOK.md`, `docs/V5_FINETUNE.md`
- `docs/WR_V2_PERFORMANCE_REPORT_20261116.md`, `docs/WR_V2_FIX_PLAN_20261118.md`, `docs/WR_V2_REWRITE_PLAN_20261118.md`, `docs/ALT_LINE_AUDIT_20261119.md`
- `docs/A13_FULL_AUDIT_BRIEF_20261126.md`, `docs/A13_FULL_AUDIT_REMEDIATION_20261126.md`, `docs/A13_REMEDIATION_PLAN_20261126.md`, `docs/A13_REVIEW_REMEDIATION_20261126_1800.md`, `docs/A13_V2_SWA_PUSH_PLAN_20261126.md`
- `docs/V5_FINAL_SECTOR_AUDIT_20261119.md`, `docs/V5_FINAL_SECTOR_PLAN_20261119.md`, `docs/V5_LATERAL_FIX_20261120.md`, `docs/V5_LATERAL_RESUME_FIX_20261120.md`, `docs/TRAINING_MODE_PLAN_20261125.md`, `docs/TRAINING_MODE_REMEDIATION_PLAN_20261125.md`
- `logs/a13_training_archive_20261119.md`, selected `logs/train_*.log`, `logs/watchdog_*.log` and `logs/telemetry/*.jsonl`
- `train_mode/checks.jsonl`, `train_mode/state.json`, `train_mode/v6_decision.json`, `train_mode/TRAINING_MODE.md`, `scripts/test_v5_replay_fix.py`
- `config_files/config.py`, `config_copy.py`, `config_v2_eval.py`, `config_v4*` archive, `config_wr_v2.py`, `config_v5_finetune.py`, `config_v5_resume.py`, `config_v5_stable.py`, `config_v5_replay.py`, `config_v6.py`, and `save/a13_iqn_v2/best_runs/A13_32_330/config.bak.py`
- `save/_v2_best_PRESERVED_20261126/` and `SHA256SUMS.txt`, `save/a13_iqn_v2/best_runs/`, `save/a13_iqn_v5_backup_20261119_finalseed/best_runs/`, `save/a13_iqn_v4/best_runs/`, `save/_swa_candidates/`
- TensorBoard event directories read only: `a13_iqn_v1`, `a13_iqn_v2*`, `a13_iqn_v4*`, `a13_iqn_v5*`, `a13_iqn_v6*`, `a13_iqn_wr*`

Unverified by this document: the exact original v1 config (file absent), the mapping of a few late-night resume segments to config files where only timestamps survive, and the attribution of the 34,040 ms TB scalar in `a13_iqn_v5_3` to a line start. These are marked in place.
