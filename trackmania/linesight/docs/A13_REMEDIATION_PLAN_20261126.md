# A13 remediation plan — 2026-11-26 (after the failed speed/lateral fix of 2026-11-25)

Status: AUDIT COMPLETE. This plan is the result of the full audit: v2 record
config vs v5 live config diff, v2-vs-v5 training timelines (TensorBoard), the
reward/curriculum/terminator code paths (working tree, diffed against commit
2173e48, 2026-11-11, which is what produced the 32.330 s lap), and the final-
sector math. The three external research subagents hit the free-usage limit
and could not run; the local audit (files cited below) stands on its own.

## Findings (ranked by evidence)

F1. The 32.330 s lap was trained with DIFFERENT code, not just a different config.
    HEAD is 2173e48 ("Policy polishing and track fix", 2026-11-11 21:21); the
    working tree has ~1,850 added lines (buffer_management +204, curriculum
    +196, learner_process +110, game_instance_manager +85, utilities +221,
    iqn +30, map_loader +74, collector_process +14). The v2 record config
    (save/a13_iqn_v2/best_runs/A13_32_330/config.bak.py) has NO
    first_action_perturbation_probability, NO policy_head_freeze_batches, NO
    engineered_lateral_penalty, and final_speed_reward_as_if_duration_s = 0.

F2. Final-sector reward math (computed with live values: 211 m window 5450-5872,
    dt=50 ms, progress 0.01/m, time -0.06/frame, finish +3.0):
    - Fast finish (V=120, excess 11 m): total -9.77 (should be ~+2).
    - Best finish possible in the window at excess 0, V=120: +3.01.
    - The lateral penalty is paid per FRAME in the zone: rate -0.005/m/s of
      excess in the window; it is LARGER when the car slows (more frames).
      Math: at V=34 with excess 11 m the finish total is -9.77; with deadband
      8 instead of 4 it is -4.19.
    - Stall scenario (V=2, excess 5 m, 20 s final-zone cutoff): pays ~-26
      (time -24 + lateral -2) vs the +3.0 a fast finish yields.
    - IMPORTANT: final_speed_reward_per_m_per_s (0.01 * 1.0) is implemented as
      `0.01 * (|v_i| - |v_{i-1}|)` (buffer_management.py:281-285), which
      telescopes to ~0.01*(v_final - v_initial) over the window: ~0 for most
      laps. It is NOT a per-frame speed reward, so the "final speed reward"
      does almost nothing.

F3. Curriculum: final seeds = 0 because final_seed_map_substring etc. are ABSENT
    from the live config (curriculum.py + game_instance_manager.py support
    them; config_copy.py has no key). The health filter
    (game_instance_manager.py:17-33, min_zone=5400, platform x=368 +-18 m)
    rejects frontier states with grounded<3 or height_delta<-2.0, which covers
    the 2-wheel rail states the car reaches in the final sector. Resume log
    (logs/train_20261125_180239.log): "seeded 850 [takeoff 499, final 0]".

F4. v2-vs-v5 regressions (all post-record): launch_assist_max_actions 1M (v2: 40);
    no perturbation (v2: none); policy_head_freeze_batches 5000 (new, v2: none);
    lateral penalty (new, v2: none); cutoffs 15 s / 20 s (v2: 2 s / 5 s);
    memory 500k/250k (v2: smaller); line A13-Race_0.5m_cl_v5.npy (v2: ext3).

F5. Recent run timeline (TensorBoard a13_iqn_v5): peak finish rate 0.63 at 8M
    frames (2026-11-14), then 0.49 @ 9.5M, 0.21 @ 10M, 0.08-0.12 @ 11.5M-12.5M,
    current (2026-11-25 18:02 resume) 0.421 -> 0.366 -> 0.294 -> 0.261 -> 0.234.
    Best lap ever 33.9 s; current 34.21 s. Failure mass 5800 = 39%.

## Hypotheses ranked

H1 (launch assist 1M hides recovery). launch_assist.py:24-45 forces accelerate
    below 2.0 m/s for the whole rollout when max_actions=1M; assisted
    transitions are skipped by the buffer, so the policy never learns to
    brake/reverse out of a stall. [code, medium-high]
H2 (lateral penalty is non-potential and outweighs the finish bonus). F2 math.
    [math, high]
H3 (final seeds 0 + health filter). [config/code, medium]
H4 (corridor/line differences). [config, medium-low]
H5 (policy head freeze + low LR at 12M). [code, medium]
H6 (line difference, v5 ghost faster than ext3). [config, low-medium]
H7 (final speed reward telescopes to ~0). [math, medium-low]

## Fix set (config + code), with A/B

M1. Lateral penalty: deadband 4.0 -> 8.0 (config_copy.py:654).
    Math: deadband 8 vs 4 at V=34, excess 11 raises the finish total from
    -9.77 to -4.19. Widening the deadband is evidence-based and reversible.
    Code test: scripts/test_lateral_penalty.py pin updates.
M2. Final seeds: add to live config (config_copy.py):
      final_seed_map_substring = "A13-Race"
      final_seed_zone_range = (5750, 5872)   # end of the final straight
      final_seed_capture_spacing_zones = 5
      final_seed_start_fraction = 0.20
      final_seed_spawn_zone_range = (5750, 5872)
    (code: curriculum.py final-seed span, game_instance_manager.py:235-241)
M3. Launch assist: test 40 (v2) vs 1M. A/B.
M4. policy_head_freeze_batches: 5000 -> 0 for the A/B baseline (the freeze is a
    v5-era mitigation; A/B it as a later option).
M5. Cutoffs: cutoff_rollout_if_no_vcp_passed_within_duration_ms = 2000,
    final_zone_no_vcp_cutoff_ms = 5000 (v2 values).
M6. Control test: run the v2 checkpoint (save/a13_iqn_v2/best_runs/A13_32_330,
    32.330 s) on the current code/config with telemetry_driver to separate
    "policy is fine, environment/reward is the limit" from "code regressed".

## A/B protocol (all read-only, on the stopped checkpoint or short micro-runs)

For each variant V in {A: M1+M2, B: M1+M2+M3(40), C: A+M5, D: A+M4}:
  telemetry_driver.py --checkpoint a13_iqn_v5 --line-starts-only --rollouts 30 \
      --port 8480 --out logs/telemetry/ab_<variant>_<ts>.jsonl
  Gate: finish rate (greedy, ~30 rollouts) > 0.40 AND best lap < 35 s.
Greedy eval needs the game up; the game is stopped now, so variants run
sequentially with the game started per variant. For longer variants, a short
10-15 min training micro-run then greedy eval is the stronger test.

## Implementation order

1. M1 + M2 + test_lateral_penalty updates; run tests (red-green).
2. M6 control (v2 checkpoint, current code): if finishes ~0, code regression;
   if finishes >0, config-only story.
3. A/B variants B/C/D with telemetry; pick the variant that restores finish
   rate with the strongest math backing.
4. Restart training on the winning config; re-enable the 2h schedule.

## Verification before declaring done
- All scripts/test_*.py green (at minimum: test_lateral_penalty,
  test_finish_geometry, test_launch_assist, test_curriculum, test_policy_head_freeze).
- Telemetry A/B tables in this file with per-variant finish rate / best lap /
  stall-zone share, each labeled with the config used.
- Training Mode degraded rule on: finish<0.45 OR eval<0.40 OR stalls>0.45
  OR brake outside 0.06-0.35 OR loss/test>1.5 OR action gap<0.12 OR best lap>34 s
  without 2h improvement.
