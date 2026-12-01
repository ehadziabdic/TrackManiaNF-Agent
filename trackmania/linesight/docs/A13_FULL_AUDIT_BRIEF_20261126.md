# A13 full training audit — evidence brief (2026-11-26 02:15)

This brief is the shared evidence base for the audit. It is read-only context. Do not
edit project files. Cite file:line when you make a claim.

## Objective
Beat the frozen v2 deliverable lap of 32.330 s with the v5 lineage trained on the
user's 31.430 s normal-route ghost. The current v5 run is stopped, in REVIEW,
because finish rate fell to 23.4% and the agent stalls against the left wall in
the final 60 m.

## Current state (2026-11-26 02:10, run stopped)
- Run: `a13_iqn_v5`, resumed 2026-11-25 18:02 from snapshot frame 8,131,347
  (`save/_snapshots/a13_iqn_v5/20261120_043536`, best 34.24 s, 70% finish before
  learning).
- Current checkpoint: 12,787,104 frames (TB), best lap 34.21 s this run,
  finish explo 0.234, eval 0.235, final stall share 5820-5860 0.247,
  brake duty 5050-5450 0.107, loss/test 0.911, action gap 0.156,
  td_error 0.109.
- Audit: failure mass 5800: 39%, 5700: 24%, 5400: 10%, 5500: 4%, 5600: 2%.
  Average zone at failure 5041, max 5862 (finish zone 5872).
- Snapshot at stop: `save/a13_iqn_v5_backup_20261126_0208_REVIEW_slow_wall`.

## v2 record config vs v5 live config (the key diff)
v2 config: `save/a13_iqn_v2/best_runs/A13_32_330/config.bak.py` (run_name a13_iqn_v2).
v5 config: `config_files/config_copy.py` (byte-identical to config.py and
config_v5_finetune.py, hash 691046344D16...).

| Knob | v2 (32.330 s) | v5 live | Risk |
|---|---|---|---|
| final lateral penalty | absent (0) | `[(0, -0.005)]`, zones 5450-5872, deadband 4.0 m | H2: non-potential per-frame cost, absent from winning recipe |
| final corridor | x 368 +/- 18 (350-386) | x 370 +/- 14 (356-384), right edge follows line +14 | H4: 8 m narrower, left edge is the physical wall |
| no-VCP cutoff | 2,000 ms | 15,000 ms | H8: allows 15 s stalls |
| final-zone no-VCP cutoff | 5,000 ms | 20,000 ms | H8: allows 20 s stalls at the finish |
| launch assist max actions | 40 | 1,000,000 | H1: forces accelerate at <2 m/s for the whole rollout, prevents brake/reverse recovery |
| first-action perturbation | key absent (old code default) | 1.0 | H6/H7: every exploration start is perturbed |
| curriculum max states | 320 | 900 | more frontier/uniform states |
| memory size | 200k/150k at 7M | 500k/250k at 7M | slower adaptation |
| LR at 10M/12M | 5e-5 / 1e-5 | 3e-6 / 5e-6 | H5: 2-10x lower, policy learns slowly |
| policy head freeze | absent (0) | 5,000 batches | H5: freezes advantage head after reward change |
| final speed reward | 0 | 1.0 (per-m-per-s 0.01) | H7: implemented as global per-frame speed-delta, not a final-sector terminal bonus |
| takeoff shaping | True | False | v2 had the one-time takeoff alignment |
| airborne reward | 0.02 in final section | 0.0 | v2 had a small airborne bonus |
| line file | `A13-Race_0.5m_cl_ext3.npy` | `A13-Race_0.5m_cl_v5.npy` (user 31.430 ghost) | H6: different line/speed profile |
| map cycle | ext3 line | v5 line | intentional |

v5 also has `engineered_grounded_reward_schedule = [(0, 0.0)]`,
`engineered_lateral_penalty_zone_lo/hi = 5450/5872`,
`final_speed_reward_as_if_duration_s = 1.0`,
`final_speed_reward_per_m_per_s = 0.01`.

## v2 vs v5 training timeline (TensorBoard)
- v2: 13.4M frames, 5,722 explo finishes, best 32.32 s, finish rate 68% at 13M,
  best-lap plateau 34 s from 3M to 9M, then 33 at 9.5M, 32 at 10M.
- v5: 12.8M frames, 6,531 explo finishes, best 33.9 s (TB), finish rate by
  500k frames: 0.35 at 3M, 0.48 at 3.5M, 0.63 at 8M, 0.39 at 8.5M, 0.33 at 9M,
  0.49 at 9.5M, 0.21 at 10M, 0.14 at 10.5M, 0.10 at 11M, 0.13 at 11.5M,
  0.08 at 12M, 0.12 at 12.5M. Best lap 34-35 s for 10M frames.
- v5 current run (since 2026-11-25 18:02): 0.421 at 19:00, 0.366 at 20:03,
  0.294 at 21:00, 0.261 at 23:00, 0.234 at 01:00.
- The v5 collapse after 10M coincides with the LR schedule dropping to 3e-6 /
  5e-6 and the epsilon re-raise to 0.12/0.06/0.03, and with the policy head
  freeze. The prior 2026-11-20 collapse was diagnosed as a value-target shock
  from refitting the restored value net at 1.5e-5-3.2e-5 instead of 1e-6.

## Final-sector failure profile (prior audit, 20 greedy line starts)
Source: `docs/V5_FINAL_SECTOR_AUDIT_20261119.md`, `logs/telemetry_v5_before_fix.jsonl`.
- 1/20 crossed the arch, at 107.76 s and 0.387 m/s (crawl).
- 2/20 reached zone 5,800+; 14/20 failed before zone 5,400.
- The agent arrives at the final sector at ~34 m/s and slows to 2-34 m/s;
  the reference ghost holds 118-141 m/s from zone 5,000 to the arch.
- The agent steers from x ~379.6 to x ~357.5, then sits at the left barrier
  with 0.3-0.5 m/s. The physical left barrier is at x 354.1-356.5.
- The audit calls this a wall stall, not a corridor violation (x 357.5 is
  inside the x>=356 corridor).
- The reference line stays near x=368 throughout the final sector.

## Curriculum evidence (resume log, `logs/train_20261125_180239.log`)
- `curriculum: 651 states, 68 m to 2875 m, line starts 2974, state starts 5579
  (frontier 2371, uniform 2358, seeded 850 [takeoff 499, final 0])`.
- Health filter rejects zones 5400-5424 (grounded=2, height_delta -6.79 to -2.58)
  and 5808-5856 (grounded=2, height_delta ~0 to -1.06), because
  `curriculum_min_wheels_grounded = 3` and `curriculum_height_delta_min_m = -2.0`.
- `final_seed_*` keys are absent from the live config; the final seed count is 0.
- The V5_FINAL_SECTOR_PLAN proposed a final seed span 5750-5872 at 20%, but the
  live run has no final seeds. The health filter is the likely reason.

## Code facts (verified by reading)
- Finish bonus: `buffer_management.py:212-214` applies `engineered_finish_reward`
  only when `"race_time" in rollout_results` and `i == n_frames - 1`.
  `rollout_results["race_time"]` is set only on a real finish
  (`game_instance_manager.py:1053-1055`). This path is correct; failures do not
  get the finish bonus.
- Lateral penalty: `buffer_management.py:227-235` adds
  `lateral_penalty_for_frame(...)` for every frame `i < n_frames - 1`.
  `lateral_penalty_for_frame` uses `state_float[62]` (car-frame lateral offset to
  the first look-ahead zone center), deadband 4.0 m, coefficient -0.005.
  It is a non-potential, per-frame cost.
- Final speed reward: `buffer_management.py:280-285` is applied to every frame
  with forward speed > 0, not gated by zone and not terminal. It rewards the
  change in speed magnitude (`0.01 * (|v_i| - |v_{i-1}|)`). It is not a
  final-sector terminal bonus despite the name.
- Launch assist: `launch_assist.py:24-45` replaces the policy action with
  `action_idx % 3` (accelerate, same steering) while
  `actions_since_spawn < max_actions` and forward speed < 2.0 m/s. With
  `max_actions = 1,000,000`, this applies to the whole rollout. Assisted
  transitions are marked `action_was_assisted` and skipped by the buffer
  (`game_instance_manager.py:1165-1171`), so the policy does not learn from the
  substituted action.
- No-VCP cutoff: `game_instance_manager.py:916-946` ends the rollout when
  `_time > last_progress_improvement_ms + _no_vcp_cutoff_ms(...)`. The cutoff is
  15,000 ms, or 20,000 ms in the final zone
  (`_no_vcp_cutoff_ms`, line 1260).
- First-action perturbation: `collector_process.py:129-133` uses
  `config_copy.first_action_perturbation_probability` for exploration rollouts
  only; eval rollouts are not perturbed. The v2 record config does not define
  the key, so the v2-era code must have had a different default or code path.
- `policy_head_freeze_batches = 5000` arms `PolicyHeadFreeze` in
  `learner_process.py:278-281`; the advantage head is frozen for 5,000 batches.

## Hypotheses to test (ranked by evidence)
H1. The 1,000,000-action launch assist traps the car at the wall and prevents the
    policy from learning to brake/reverse/steer out; assisted transitions are
    skipped, so the policy never learns recovery.
H2. The lateral penalty (-0.005 per frame beyond 4 m in 5450-5872) is a
    non-potential cost absent from the 32.330 recipe; it changes the optimal
    policy and encourages slow/centerline behavior, and it is strongest at low
    speed (more frames in the zone).
H3. The final sector is structurally under-sampled: final seeds are 0 because
    the health filter rejects 2-wheel rail states. The agent only practices the
    final 100 m as the tail of a full run.
H4. The narrower final corridor (14 m vs 18 m) and the line-following right edge
    increase termination risk and make the policy risk-averse (slow).
H5. The low LR (3e-6/5e-6) plus the 5,000-batch policy freeze after the reward
    change locked the policy into a slow local optimum; the value shock was
    never fully recovered.
H6. The v5 line (user 31.430 ghost) has a faster/tighter speed profile than
    ext3; the policy has not learned it, so it plateaus at 34 s.
H7. The final speed reward is too weak and misimplemented (global acceleration,
    +0.01 per m/s) to change speed preference.
H8. The 20 s final no-VCP cutoff lets the car stall at the wall for 20 s; the
    policy may prefer a known termination to risking a crash.

## Open questions for the audit
1. Reproduce the current checkpoint's final-sector behavior with
   `scripts/telemetry_driver.py --checkpoint a13_iqn_v5 --line-starts-only
   --rollouts 20 --port 8480 --out logs/telemetry_v5_audit_20261126.jsonl`.
2. A/B the lateral penalty (0.0 vs -0.005) and the launch assist (40 vs 1M) on
   the same checkpoint, same seeds, 20 line starts each. Which one restores the
   finish rate?
3. Run the v2 checkpoint (32.330) on the current v5 config/corridor to see
   whether the policy or the environment/reward is the limiting factor.
4. Check the upstream Linesight repo/config for the same knobs and any known
   A13 final-sector fixes.
5. Decide whether to (A) repair the v5 resume, (B) start a fresh v5 lineage with
   the v2 recipe + v5 line, or (C) fine-tune v2 on the v5 line. Each option
   needs a cost/benefit and a rollback.

## Files
- `config_files/config_copy.py`, `config.py`, `config_v5_finetune.py` (live v5)
- `save/a13_iqn_v2/best_runs/A13_32_330/config.bak.py` (v2 record)
- `trackmania_rl/buffer_management.py` (reward assembly, lateral penalty)
- `trackmania_rl/multiprocess/learner_process.py` (LR, freeze, schedules)
- `trackmania_rl/multiprocess/collector_process.py` (first-action perturbation)
- `trackmania_rl/tmi_interaction/game_instance_manager.py` (cutoffs, health filter,
  launch assist, finish)
- `trackmania_rl/tmi_interaction/curriculum.py` (seeded spans, selection)
- `trackmania_rl/tmi_interaction/launch_assist.py`
- `scripts/train_mode_check.py`, `scripts/train_mode_audit.py`
- `docs/V5_FINAL_SECTOR_AUDIT_20261119.md`, `docs/V5_FINAL_SECTOR_PLAN_20261119.md`
- `docs/V5_LATERAL_RESUME_FIX_20261120.md`, `docs/V5_FINETUNE.md`
- `logs/telemetry_v5_before_fix.jsonl`, `logs/train_20261125_180239.log`
- `train_mode/state.json`, `train_mode/checks.jsonl`
