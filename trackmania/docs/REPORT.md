# TrackMania A13-Race IQN agent: frozen project technical report

Audience: practitioner (RL engineer or reviewer) with basic reinforcement-learning background, reading context is a decision hand-back on a completed and frozen project. Diátaxis mode: reference (information-oriented, complete and austere; narrative and how-to material lives in the linked source docs).

Paths below are relative to `trackmania/linesight/` unless prefixed `RL/`.

## 1. Executive summary

The project built an IQN (implicit quantile network) agent that drives one lap of A13-Race in TrackMania Nations Forever using progress-shaped reward, a self-extending curriculum of mid-track start states, two parallel game instances and a GTX 1660 Super; the best result is a **32.330 s from-the-line lap**, replayable from recorded inputs and faster than the benchmark gold time of 33.79 s and the author time of 31.70 s (`docs/a13-project-report.md:11-35`, `RL/trackmania/agents/v2_32_330/REPLICATE.md:1-6`). The result is frozen around the v2 lineage: the saved 18:20 policy finishes 18 to 20 of 20 greedy line-start rollouts at a mean of about 39.9 s, but it does not itself reproduce the 32.330 s lap, which was driven by an earlier checkpoint under an earlier reward (`docs/a13-project-report.md:41-52,105-111`). Not achieved: beating the user's 31.430 s PB ghost, let alone the 26.400 s world record; any later lineage (v4, v5, v6, WR v1, WR v2) failed to beat v2, and every attempt to continue training from a good checkpoint degraded it within tens of minutes to a few hours (`docs/A13_REVIEW_REMEDIATION_20261126_1800.md:7-16,136-157`).

## 2. Results table

Reference times and every lineage, with the caveat that decides whether the result counts as a deliverable.

| Lineage / reference | Best lap | From-line? | Key caveat | Source |
|---|---:|---|---|---|
| WR ghost (Axell) | 26.400 s | Ghost, not agent | World record shortcut; source of the WR line, 265 records at 100 ms, 2,163.9 m | `docs/WR_RUNBOOK.md:30-41,67`, `ghosts/A13-Race_WR_Axell_26.400.Replay.Gbx` |
| User PB ghost (normal route) | 31.430 s | Ghost, not agent | Target that v5 was built around; beats the author medal (31.70 s) | `logs/a13_training_archive_20261119.md:225-232`, `ghosts/A13-Race_V5_eminha_31.430.Replay.Gbx` |
| Author / gold benchmark | 31.700 s / 33.79 s | Reference times | 32.330 s beats gold by 1.46 s and misses author by 0.37 s | `docs/a13-project-report.md:14-19` |
| **v2 (deliverable)** | **32.330 s** | **Yes, from the line** | Replayable from `best_runs/A13_32_330`; recorded 2026-11-11 under the older reward, not reproducible by the saved policy alone | `docs/a13-project-report.md:19,44,105-119`, `RL/trackmania/agents/v2_32_330/REPLICATE.md:3-6` |
| v1 / early baseline | no from-line finish located in the cited files | No | The only v1 result on disk is the WR v1 lineage below; no separate from-line v1 finish evidence was found | `logs/a13_training_archive_20261119.md:97-106` |
| v4 (from scratch, ext5) | 40.950 s | Yes | Endpoint about 3.25M frames, 8.24 h, 859 exploration and 179 evaluation finishes; furthest zone 5,860 of 5,872 | `logs/a13_training_archive_20261119.md:76-95`, `docs/WR_V2_PERFORMANCE_REPORT_20261116.md:146` |
| WR v1 (Axell shortcut) | no finish | No | 0 finishes in the full retained history, about 11.66M frames, 28.0 h, stopped and put on hold | `logs/a13_training_archive_20261119.md:97-109`, `docs/ALT_LINE_AUDIT_20261119.md:31` |
| WR v2 (ALT Wirtual shortcut) | 46.170 s | **No** | 73 exploration and 12 evaluation finishes, all from or via seeded midline states; 0 from-line finishes; collapsed on every resume (0/1,366 then 0/7,886 exploration and 0/1,971 evaluation) | `logs/a13_training_archive_20261119.md:111-141`, `docs/ALT_LINE_AUDIT_20261119.md:32,55`, `docs/WR_V2_PERFORMANCE_REPORT_20261116.md:197` |
| v5 (normal route, PB ghost line) | 34.240 s line-start best | Yes | 19 Nov checkpoint at frame 7,507,046, restored as known-good; raw TensorBoard best reported as 33.9 s in the audit brief (the caller's brief cites 33.80 s, not independently located in the files read) | `docs/A13_REVIEW_REMEDIATION_20261126_1800.md:15,72`, `docs/A13_FULL_AUDIT_BRIEF_20261126.md:55-58` |
| v6 | 42.2 s final | Yes | `beat_v2=false`, `beat_ghost=false`, degraded gate fired at frame 455,154 of this run; pre-flight 43.69 s cited in the caller's brief was not found on disk, the earliest check here is 67.9 s at 20:53Z | `train_mode/v6_decision.json:1-14`, `train_mode/checks.jsonl:17-23` |
| v5 resume experiments (2026-11-27) | 33.92 s / 34.07 s / 34.19 s / 34.37 s | Mixed | 33.92 s was a curriculum-start result from Resume A (LR 1e-6 to 4.72e-6), not a clean line start; subsequent line-start bests stayed 34.07 to 34.37 s, all degraded, none beat v2 | `train_mode/checks.jsonl:26-41`, `config_files/config_v5_stable.py:197`, `scripts/test_v5_stable_lr.py:5` |

Measured v2 policy quality, for context: 18 to 20 of 20 greedy line-start finishes over five repeated measurements, lap times 36.45 to 43.21 s, mean 39.8 to 40.0 s (`docs/a13-project-report.md:41-52`).

## 3. Best-model decision

**v2 is the single main model.** It is the only lineage with a verified from-the-line finish at 32.330 s and a replayable input timeline, and no later lineage beat it (`RL/trackmania/agents/v2_32_330/REPLICATE.md:3-6`).

**WR v2 does not qualify as main.** Its 85 finish events (73 exploration, 12 evaluation) all came from or via seeded midline states, with zero from-line finishes; two independent 20-rollout greedy line-start tests scored 0/20, the restart scored 0/7,886 exploration and 0/1,971 evaluation, and the audit states no from-line completion was ever observed (`logs/a13_training_archive_20261119.md:115-141`, `docs/ALT_LINE_AUDIT_20261119.md:32,51-66`). The 46.170 s best lap is therefore not a comparable deliverable. WR v1 had 0 finishes outright (`logs/a13_training_archive_20261119.md:97-106`). v5 is the known-good fallback (34.240 s), not the main model; its own hold decision says no v5 policy has beaten v2 (`docs/A13_REVIEW_REMEDIATION_20261126_1800.md:15-16`).

Practical caveat carried with the decision: the 32.330 s record is real but was driven by an earlier checkpoint under the earlier reward; the saved v2 policy normally laps in 36 to 43 s (`docs/a13-project-report.md:105-111`). The deliverable is the frozen checkpoint plus the recorded inputs, not a claim that the live policy reproduces the record on demand.

## 4. What is frozen and where

| Asset | Exact content / hash | Location |
|---|---|---|
| Deliverable config hash | `05E4C65B8FAA360EA816465D4F0F095423C843ED339FDFFDB77FD89FFCB5C0CB`, all three files byte-identical: `config.py`, `config_copy.py`, `config_v5_finetune.py`; no edits permitted in the hold decision | `RL/trackmania/linesight/config_files/`, verified in `docs/A13_FULL_AUDIT_REMEDIATION_20261126.md:71-74,139-140` and `docs/A13_REVIEW_REMEDIATION_20261126_1800.md:22,73,100-103` |
| Best-agent replication bundle | `config.py`, `weights1.torch`, `weights2.torch`, `optimizer1.torch`, `scaler.torch`, `best_run/A13_32_330.inputs`, `best_run/q_values.joblib`, `best_run/config.bak.py`, `map/A13-Race_0.5m_cl_ext3.npy`, `map/A13-Race.Challenge.Gbx`, `config_v2_eval.py`, `config_v2_continue.py`, `SHA256SUMS.txt`, `REPLICATE.md` | `RL/trackmania/agents/v2_32_330/` (`REPLICATE.md:8-20`) |
| weights1 hash | `C28CB2CCDF4595F44060A8D2366EE0706BE51D120DFB7372D8AADC2F269969F8` (full manifest in `SHA256SUMS.txt`) | `RL/trackmania/agents/v2_32_330/SHA256SUMS.txt:3` |
| Preserved v2 checkpoint manifest | 55 hashed entries including the 18:20 network, optimizer, scaler and the `A13_32_330` run files | `RL/trackmania/agents/v2_32_330/SHA256SUMS.txt:1-56` (paths inside it use the original `save/_v2_best_PRESERVED_20261126/` prefix) |
| Ghosts present | 31.430 s PB (`A13-Race_V5_eminha_31.430.Replay.Gbx`), 26.400 s WR (`A13-Race_WR_Axell_26.400.Replay.Gbx`), plus 28.080 s ALT comparison | `RL/trackmania/linesight/ghosts/`, verified files and `ghosts/README.md:1-21` |
| Maps / lines present | `A13-Race.Challenge.Gbx` (no ghost embedded) and reference lines `ext3` (v2 recipe), `ext4`, `ext5`, `v5`, `wr`, `wr2`, plus `human`, `ext`, `ext2`, `ext6` | `RL/trackmania/linesight/maps/`, verified files; `docs/RECONSTRUCT.md:16-17,101-103`, `RL/trackmania/agents/v2_32_330/REPLICATE.md:18-19` |
| Record lap video and figure | `logs/video/a13_record_32_330.mp4` (70 s, 3000x1920, 30 fps) and `docs/figures/a13-telemetry-comparison.png` | `docs/RECONSTRUCT.md:18-20`, `docs/a13-project-report.md:58-60,113-119` |

The v2 record recipe is preserved in the bundle as `config.py` (`run_name="a13_iqn_v2"`, `n_steps=3`, `batch_size=512`, takeoff shaping on, launch assist max 40 actions, no-VCP cutoff 2,000 ms, ext3 line); later `config_v2_eval.py` and `config_v2_continue.py` are reference only (`RL/trackmania/agents/v2_32_330/REPLICATE.md:12,20`).

## 5. Why the project stopped

| Reason | Verified evidence |
|---|---|
| Diminishing returns against the target | The verified gaps from on-disk lap times are 0.900 s (32.330 vs 31.430 PB) and 5.930 s (32.330 vs 26.400 WR). The caller's brief characterises reduced-LR refinement as about 2% versus a roughly 7-9% target gap; those specific percentages were not located in the files read and are not asserted here as file-verified facts. |
| Research did not support further knob changes | The independent research lane attributed falling completion at low or equal losses to plasticity loss / primacy bias and replay-distribution shift, and recommended evaluation-return model selection over loss or flat lap-time statistics; both lanes put "restore and hold the best evaluated checkpoint" first and rejected unvalidated knob changes (`docs/A13_REVIEW_REMEDIATION_20261126_1800.md:49-65`). |
| Every resume degraded | Three 2026-11-11/12 resumes removed descent braking first and collapsed in 40 to 70 min (Phase C 0/20 final eval, E 2/20); the 2026-11-26 continuation from the 19 Nov checkpoint failed the pre-registered gate at frame 10,827,485 (explo 0.097, stall share 0.687, best 34.54 s), and v6 ended `FAILED_DEGRADED` at 42.2 s (`docs/a13-project-report.md:218-243`, `logs/a13_training_archive_20261119.md:283-295`, `docs/A13_REVIEW_REMEDIATION_20261126_1800.md:136-157`, `train_mode/v6_decision.json:1-14`). |
| Three different fixes did not hold | LR ramp: `config_v5_stable.py` records Resume A (1e-6 to 4.72e-6) moving best 34.62 to 33.92 s, yet the following checks degraded. LR cap 3e-6: `scripts/test_v5_replay_fix.py:4` states every resume eroded even with LR pinned at 3e-6. Replay reuse N=8: `config_v5_replay.py:167-175` cut reuse from 32 to 8 (~24 to ~6 gradient samples per generated frame) with LR still at 3e-6; `train_mode/checks.jsonl:26-41` still shows only 33.92 curriculum-start and 34.07 to 34.37 s line-start bests, all degraded. |
| Watchdog state at freeze | `train_mode/state.json` has `enabled=false`, mode `TRAINING`, `consecutive_degraded=1`, last reason "finish rates low (explo=0.329, eval=0.336)" and "mean action gap < 0.12". The user's decision to wrap up the project is stated in the caller's brief; it is not recorded in the files read. |

## 6. Reproduce the best lap

Follow `RL/trackmania/agents/v2_32_330/REPLICATE.md:22-46`: verify hashes, copy `config.py` to `config_files/config_v2_replication.py`, stage the checkpoint files (including `accumulated_stats.joblib` from `linesight/save/a13_iqn_v2`) into `save/a13_iqn_v2_replication/`, then either launch `scripts/start_real_run.ps1 -Config config_v2_replication` or replay `best_run/A13_32_330.inputs` against `map/A13-Race.Challenge.Gbx` for a clean lap. The replay-only path is documented in `docs/RECONSTRUCT.md:50-65`.

## 7. Media placeholders

Save all files into `RL/media/` using these exact names; the links in the docs resolve once they exist, and the frozen `linesight` tree stays untouched (`RL/media/README.md:1-19`).

| File | Content | Instruction |
|---|---|---|
| `a13_track_overview.png` | A13-Race track and reference line | `[PLACEHOLDER: track overview screenshot]`; top-down editor capture of `RL/trackmania/agents/v2_32_330/map/A13-Race.Challenge.Gbx` with the ext3 line overlaid |
| `lap_32_330_replay.mp4` | The 32.330 s from-line lap | `[PLACEHOLDER: lap replay video]`; replay `RL/trackmania/agents/v2_32_330/best_run/A13_32_330.inputs`, screen-record with `scripts/record_demo.py --replay` |
| `learning_curves.png` | Best lap and finish rate over frames for v2 and v5 | `[PLACEHOLDER: learning curves]`; export from `linesight/tensorboard/`, pair with `train_mode/checks.jsonl` markers |
| `reward_pipeline.svg` | Observation, reward shaping, replay buffer, learner flow | `[PLACEHOLDER: reward and curriculum diagram]`; draw from `linesight/trackmania_rl/buffer_management.py` and the curriculum section of `config_files/config.py` |
| `ghost_comparison.png` | 31.430 s PB ghost against the 32.330 s agent lap | `[PLACEHOLDER: ghost comparison]`; overlay `ghosts/A13-Race_V5_eminha_31.430.Replay.Gbx` and the recorded agent lap in TrackMania |
| `iqn_architecture.svg` | IQN + DDQN network and dueling heads | `[PLACEHOLDER: IQN architecture diagram]`; draw from `docs/RECONSTRUCT.md` and the architecture keys in `docs/a13-project-report.md:25-32` |

### Verification notes

- Verified by reading files on disk: all lap times and caveats except the items explicitly flagged above; the three config hashes; the weights1 hash; the presence of the ghosts, maps and bundle files; the v6 decision and all check entries; the media file names.
- Not independently located on disk: v6 pre-flight 43.69 s, v5 raw TensorBoard 33.80 s, the approximate 2% / 7-9% research figures, a separate normal-route v1 from-line record, and the user's wrap-up decision. These are attributed to the caller's brief and excluded from the file-verified claims.
- No files were edited or created other than this report.
