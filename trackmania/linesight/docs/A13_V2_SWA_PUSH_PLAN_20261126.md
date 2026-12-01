# A13 v2 SWA push: validated plan (2026-11-26 19:35Z)

Status: REVIEW (held). Training stopped, config hash `05E4C65B...C0CB`,
live save = 19 Nov v5 known-good. This plan replaces the v5 continuation path.

## Goal

Beat the user's PB ghost of **31.430 s** with an agent lap (v2 record 32.330 s
is the milestone; 31.430 s is the target). No human input required.

## Why the v5 lineage is abandoned

- Continued training from the 19 Nov v5 checkpoint eroded: explo finish
  0.443 -> 0.097, final stalls 0.167 -> 0.687, best lap 34.240 -> 34.54 s.
- Falsification gate at 10,827,485 frames FAILed all three conditions after
  the replay buffer had refilled; v2-style recovery did not occur.
- No config knob has evidence support; two shaping attempts regressed.

## Why v2 final-weight continuation is also abandoned

- `docs/WR_RUNBOOK.md:191-196`: resuming v2 from the 18:20 weights three
  times collapsed in 40-70 minutes each time.
- Re-measured greedy line-start distribution of the frozen policy: 18-20/20
  finishes, mean 39.9 s, best 36.45 s (`docs/RECONSTRUCT.md:69-78`). The
  32.330 s is one recorded lap (`best_runs/A13_32_330/A13_32_330.inputs`),
  not the distribution's best.
- Replay buffer is not persisted anywhere (`buffer_utilities.py:302-325`),
  so every restart rebuilds a narrow on-policy buffer (primacy-bias risk).

## Decision

Use **stochastic weight averaging (SWA) over the winning v2 trajectory**,
selected by **evaluated lap time** with the frozen-checkpoint evaluator. This
is the lowest-risk, best-supported last-percent method (Nikishin et al. 2018
UDL; Anschel et al. ICML 2017; Polyak/EMA standard in Rainbow). No shaping,
no policy freeze, no reward or buffer changes.

1. Candidate set (all v2, same lineage / ext3 line):
   - `save/_snapshots/a13_iqn_v2/20261112_{041306,044342,045842,051342,052842}`
     (the five snapshots around the 04:43 32.330 s record).
   - SWA over those five; SWA over all 11 snapshots; EMA-weighted SWA toward
     the record window.
   - `save/a13_iqn_v2/best_runs/weights1.torch` (record-moment weights).
   - `save/a13_iqn_v2/weights1.torch` (18:20 final weights) as control.
2. Build each candidate into `save/_swa_candidates/<name>/` with
   `weights1.torch`, `weights2.torch` and the matching optimizer/scaler/stats.
3. Evaluate each with `scripts/telemetry_driver.py --line-starts-only
   --checkpoint <candidate> --rollouts 24`, under the **v2 record config**
   staged into `config_files/config.py` and `config_copy.py` (v2 cutoffs
   2 s / 5 s, assist 40, ext3 line, corridor 368+/-18). Record best lap,
   finish rate, mean lap.
4. Promote a candidate only if its evaluated best lap < 32.330 s (and finish
   rate no worse than the v2 baseline). If any candidate < 31.430 s, send the
   one-shot Telegram immediately and stop.
5. If none beats 32.330 s, the averaged policy becomes the resume point for a
   single training experiment with **persisted replay buffer** (the
   literature-endorsed primacy-bias fix), low LR, and evaluation-gated
   checkpoint selection. That is a separate, gated step, not part of SWA.

## Compatibility fixes required for any v2-based run

`config.bak.py` predates current code. Add (evidence from internal lane):
- `first_action_perturbation_probability = 0.0` (collector reads it
  unconditionally at `collector_process.py:129-133`);
- `takeoff_shaping_enabled = False` (latch bug fixed; `True` now applies a
  new negative bonus, `config_v5_finetune.py:591-600`);
- `engineered_airborne_tunnel_lo = 4800` (neutralises new airborne gate,
  `buffer_management.py:248-262`);
- snapshot rotator 900 s / 24 kept (safety only, zero reward impact).

Keep v2 cutoffs 2 s / 5 s, assist 40, ext3 line, corridor 368+/-18,
curriculum 320, memory 200k/150k, no lateral/final-speed/steering-flip term,
no policy freeze, v2 LR schedule (1e-5 at 12.94M).

## Gates and rollback

- Red-green: candidate builder and check rewiring tests must fail before and
  pass after; full `scripts/test_*.py` suite green.
- Never overwrite `save/a13_iqn_v2` or `save/a13_iqn_v5`. The 19 Nov v5
  known-good remains the fallback deliverable (34.240 s).
- Evaluation is read-only with respect to training; no game result changes a
  checkpoint.
- Stop and reopen REVIEW if a training experiment fails: 250k-frame explo
  finish < 0.45, final stalls > 0.25, or brake duty outside 0.06-0.35.

## Edit history

- 2026-11-26 19:35: created after both research lanes returned.
