# A13 v5 full audit: validated remediation (2026-11-26)

Status: training STOPPED, mode REVIEW, checkpoint snapshotted. This plan replaces
`docs/TRAINING_MODE_REMEDIATION_PLAN_20261125.md` and supersedes the 2026-11-25
speed/lateral fix, which is reverted.

## Verdict

The 2026-11-25 fix was not an under-tuned knob. It reintroduced a reward change
into a value network that had already collapsed once from exactly that kind of
change. Three post-record additions plus a gutted LR schedule explain the whole
regression. The healthy v5 recipe is preserved byte-for-byte in
`save/a13_iqn_v5/best_runs/A13_34_240/config.bak.py` (19 Nov, 34.240 s, 37-58%
explo finish rate at 7.5-8.0M frames).

## Evidence (all re-measured this session)

1. Config provenance. The repo has two commits, both 2026-11-11, before the
   32.330 s record (2026-11-12 04:43). The v2 record config has NO
   `first_action_perturbation_probability`, NO `policy_head_freeze_batches`,
   NO `engineered_lateral_penalty_*`, and `final_speed_reward_as_if_duration_s = 0`.
   Those are post-record additions.
2. Healthy-vs-live diff. Comparing the 19 Nov best-run config with the live
   config, every reward/curriculum/cutoff/assist knob is IDENTICAL except:
   lateral penalty (absent -> -0.005), policy head freeze (0 -> 5000), final
   speed reward (0 -> 1.0), and the LR schedule.
3. LR regression. Healthy/v2: 5e-5 at 10M, 1e-5 at 12M. Live: 1e-6 at 9.6M,
   3e-6 at 10.5M, 5e-6 at 12M. At 8M frames the healthy LR is 5e-5 and the
   live LR is ~2.6e-6, a 19x cut. The policy could not refit after the reward
   change.
4. Reward math. `constant_reward_per_ms = -0.0012`, `ms_per_action = 50`,
   progress +0.01/m, finish +3.0. The lateral penalty is per FRAME, not per
   metre of travel: -0.005 x excess_m x frames. On the two recorded
   final-sector trajectories (`logs/telemetry_v5_before_fix.jsonl`) it sums to
   21.17 and 27.85 against a +3.0 finish bonus. It is 7-9x the bonus, so a
   slow off-line finish is net-negative and termination is rational. It is
   non-potential and absent from the winning recipe.
5. Speed term is inert by construction. `buffer_management.py:280-285` adds
   0.01 x (|v_i| - |v_i-1|). That telescopes to ~0.01 x (v_end - v_start), a
   boundary term of about +1 on a line start, not a final-sector speed
   incentive. It cannot be expected to fix a 34 m/s vs 120 m/s gap.
6. Assist trap. The live launch assist is active for 1,000,000 actions,
   i.e. the whole rollout. The two final-sector trajectories contain 74 and
   146 assisted frames, where brake/steer is overridden by accelerate and the
   transition is skipped by the buffer. The policy receives no learning signal
   from the wall stall. The 19 Nov healthy recipe already had the 1M assist,
   so the assist alone is not sufficient to cause the collapse; combined with
   a negative-value target it makes recovery impossible.
7. Failure profile. 18/20 line starts ended in `no_vcp_cutoff`; only 2 reached
   the final sector. Mean speed there 5.4-7.1 m/s (reference 118-141 m/s).
   Best lap never improved below 34.04 s in v5.

## Causal chain

Lateral penalty (+ speed term) -> per-frame cost up to 9x the finish bonus ->
slow/off-line finishing is net-negative -> finish rate and speed fall -> value
target shifts under the restored net -> LR cut 19x and advantage head frozen
for 5000 batches -> net never refits -> policy stays in slow wall-stall
optimum -> 1M assist skips the stall frames -> no recovery signal.

## Decision

Option A: restore the healthy 19 Nov v5 recipe and checkpoint. Rejected options:
- Keep the lateral penalty at a smaller value: it is non-potential, absent from
  every winning recipe, and its per-frame scaling still dominates the bonus.
- Fix the speed term in place: unvalidated reshaping on a collapsed value net
  repeats the same value-shock failure. Deferred until the baseline is healthy.
- Fine-tune the frozen v2 policy on the v5 line: different route profile, and
  the v5 lineage already reached 34.24 s; the cheaper path is to restore it.

## Exact edits (all three config files must stay byte-identical)

Files: `config_files/config.py`, `config_files/config_copy.py`,
`config_files/config_v5_finetune.py`.

| Knob | From (live) | To (19 Nov healthy) |
|---|---|---|
| `final_speed_reward_as_if_duration_s` | 1.0 | 0 |
| `final_speed_reward_per_m_per_s` | 0.01 | 0 (derived from the above) |
| `engineered_lateral_penalty_schedule` | [(0, -0.005)] | [(0, 0.0)] |
| `engineered_lateral_penalty_deadband_m` | 4.0 | 8.0 |
| `policy_head_freeze_batches` | 5000 | 0 |
| `lr_schedule` | 9.6M/10.5M/12M = 1e-6/3e-6/5e-6 | 10M/12M = 5e-5/1e-5, with the 12.9M/13.9M/15.5M tail |

Unchanged deliberately (already present in the healthy recipe):
`first_action_perturbation_probability = 1.0`, `launch_assist_max_actions =
1_000_000`, `cutoff_rollout_if_no_vcp_passed_within_duration_ms = 15_000`,
`final_zone_no_vcp_cutoff_ms = 20_000`, `curriculum_max_states = 900`,
corridor 370 +/- 14, `takeoff_shaping_enabled = False`, airborne reward 0.

## Checkpoint restore

Source: `save/a13_iqn_v5_backup_20261119_finalseed` (frame 7,507,046,
best 34.240 s). Copy `weights1.torch`, `weights2.torch`, `optimizer1.torch`,
`scaler.torch`, `accumulated_stats.joblib`, `curriculum_0.pkl`,
`curriculum_1.pkl` into `save/a13_iqn_v5`. Keep the current regressed state
at `save/a13_iqn_v5_backup_20261126_0208_REVIEW_slow_wall`.

The older snapshot `save/_snapshots/a13_iqn_v5/20261120_043536` was rotated
out (24 snapshots x 15 min) and no longer exists on disk.

## Verification gates

Red-green tests first:
- `scripts/test_speed_final_sector.py` rewritten to assert the restored values.
- `scripts/test_resume_recovery_config.py` rewritten to assert the 19 Nov LR
  schedule and no freeze.
- Full `scripts/test_*.py` suite must pass.

Runtime gates after restart (first 2 h, then the 2 h scheduled check):
- explo finish rate >= 0.30 over >= 200 rollouts AND eval >= 0.25
- final stalls (zones 5820-5860) <= 0.25
- brake duty in 5050-5450 within 0.06-0.35
- loss/test <= 1.5, action gap >= 0.12
- best lap <= 34.24 s within 4 h, or a clear improving trend (>= 0.5 s in 2 h)

If any gate fails for two consecutive checks: stop, snapshot, reopen REVIEW.

## Deferred (recorded, not built)

A mathematically correct speed incentive: terminal speed bonus at the finish
or a curvature-aware speed profile, introduced at a clean checkpoint with an
A/B over 20 line starts. Not mixed into this restore.

Final-sector seeding via the health filter: `curriculum_health_filter_enabled`
rejects 2-wheel rail states (`grounded=2`, `height_delta`), so final seeds are
0. The healthy recipe had no final seeds either, so this is deferred.

## Rollback

Stop training with `scripts/stop_real_run.ps1`; restore
`save/a13_iqn_v5_backup_20261126_0208_REVIEW_slow_wall` into `save/a13_iqn_v5`;
restore the previous config from that backup's `config_copy_at_stop.py`.

## Implementation status (2026-11-26 02:45, completed)

- Red-green: both rewritten regression tests failed against the live config,
  then passed after the edit. Full `scripts/test_*.py` suite: 25 passed, 0 failed.
- Three config files byte-identical, SHA-256
  `05E4C65B8FAA360EA816465D4F0F095423C843ED339FDFFDB77FD89FFCB5C0CB`.
- Checkpoint restored from `a13_iqn_v5_backup_20261119_finalseed` into
  `save/a13_iqn_v5`; all seven files hash-match. Stats: 7,507,046 frames,
  best 34.240 s. Failed run preserved at
  `save/a13_iqn_v5_backup_20261126_0208_REVIEW_slow_wall`; its TensorBoard
  stream preserved at `tensorboard/a13_iqn_v5_3_backup_20261126_REVIEW`.
- `train_mode/state.json` reset: mode TRAINING, started_at 2026-11-26T01:35Z,
  consecutive_degraded 0.
- Training restarted 02:35 local: trainer 18100, watchdog 21264, rotator 20316,
  collectors 16020/22876, games 16652/7804 on ports 8478/8479. Log
  `logs/train_20261126_023509.log`; "policy head freeze armed for 0 batches"
  confirms the new config loaded; no tracebacks.
- Canary (first ~6 min): 41/107 explo finishes (38.3%), 10/26 eval (38.5%),
  best 34.26 s explo / 34.90 s eval, live LR ~1.05e-5 rising toward 5e-5.
- Open limitation: the OpenChamber schedule task `b1513b28-...` could not be
  located or toggled from this session (not in Windows Task Scheduler, and its
  DB is locked by the running app). State is TRAINING, so checks will work
  whenever the task fires; verify its enabled state in OpenChamber UI.
