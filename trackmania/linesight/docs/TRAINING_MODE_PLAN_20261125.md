# Training Mode Implementation Plan (A13, 2026-11-25)

## Goal
Automate an A13 training run with 2h autonomous health checks, auto-remediation
when performance degrades, and a persistent audit/research/replan/restart loop.

## Deliverables
1. `Trackmania\linesight\train_mode\TRAINING_MODE.md` (base, editable) — done.
2. `Trackmania\linesight\train_mode\state.json` — runtime state (`enabled`,
   `started_at`, `reference_best_lap_ms`). Written by the check script.
3. `Trackmania\linesight\scripts\train_mode_check.py` — 2h check; writes
   `train_mode\checks.jsonl`; prints `TRAIN_MODE_REPORT`.
4. `Trackmania\linesight\scripts\train_mode_audit.py` — diagnose where the agent
   fails; appends to `train_mode\audit.txt`.
5. Repurpose schedule task `b1513b28-709b-4462-85ae-293027960f56`
   ("A13 Training Mode (2h check)"): cron `0 */2 * * *` (every 2h), timezone
   `Europe/Warsaw`, prompt runs `train_mode_check.py`. Enabled only in training
   mode; toggled off on stop.

## Check metrics (all from TB, TensorBoard dir `tensorboard\a13_iqn_v5*`)
| Metric | Source tag / def |
|---|---|
| `best_lap_ms` | min of `explo_race_time_finished_trained_A13` |
| `best_lap_2h_ms` | min of lap finishes in last 2h |
| `est_best_to_beat_ms` | linear trend fit of best lap, projected onto 32330 ms reference |
| `explo_finish_rate` | mean of `explo_race_finished_trained_A13` |
| `eval_finish_rate` | mean of `eval_race_finished_trained_A13` |
| `brake_duty_5050_5450_mean` | mean of `brake_duty_fly_window_A13` where zone>=5050 |
| `final_stall_share_5820_5860` | share of non-finish zone-marks in [5820,5860] |
| `loss_test_ratio` | last `loss` / `loss_test` |
| `mean_action_gap_A13`, `td_error_mean_mean`, `cumul_frames` | last values |

## Degraded rule (2 consecutive 2h checks -> REVIEW)
degraded(check) =
- explo < 0.45 AND eval < 0.40, OR
- final stalls > 0.45, OR
- brake duty (5050-5450) < 0.06 or > 0.35, OR
- loss/test ratio > 1.5, OR
- mean_action_gap_A13 < 0.12, OR
- best_lap > 34000 with no 2h improvement
Two consecutive degraded checks -> state mode REVIEW (anti-flapping: HYSTERESIS,
2-consecutive rule). Mode REVIEW clears on the first healthy check. When
training is not running, the check skips (training-not-running; no false gates).

## Remediation loop (on REVIEW)
1. Stop: `stop_real_run.ps1`; snapshot save folder (`save/_snapshots\...`).
2. Audit: `train_mode_audit.py` → problem statement (failure zones, brake, laps).
3. Deep research with independent research-specialists (find verified fixes).
4. Plan: `docs\TRAINING_MODE_REMEDIATION_PLAN_<ts>.md`.
5. Validate plan with plan-validation subagent.
6. Implement + red-green tests (Python scripts, py_compile at minimum).
7. Restart training; turn the 2h schedule back on.
8. Loop until user says `stop training` (toggle off + stop) — Telegram for
   human-only confirmations (default: none).

## Rollback / remediation
1. Stop: `stop_real_run.ps1`; snapshot save folder (`save/_snapshots\a13_iqn_v5\...`).
2. Audit: `train_mode_audit.py` → problem statement (failure zones, brake, laps).
3. Deep research with independent research-specialists (find verified fixes).
4. Plan: `docs\TRAINING_MODE_REMEDIATION_PLAN_<ts>.md` (validated with architecture-reviewer).
5. Implement + red-green tests (py_compile at minimum).
6. Restart training; turn the 2h schedule back on.

## Risks / guards
- Never commit to GitHub (global rule) — no git ops.
- Don't delete user data; snapshot folders first.
- Ensure no process is left listening on 8478/8479 after stop (verify, like
  the prior rollout audit).
- state.json `enabled` + `mode` are the single source of truth; when the user
  says stop: toggle schedule off, set `enabled=false`, stop training.
- `scripts/train_mode_check.py` exits 0 always (check, not gate).

## Research-informed design (2026-11-25, two research-specialists)
- Anti-flapping / escalation (SGD-ER style): implemented as 2-consecutive +
  REVIEW state machine + hysteresis; SGD-ER restarts on stagnation are cited.
- Best-lap extrapolation: linear fit of best-lap trend; Mann-Kendall+Sen noted.
- Early warning via CUSUM on loss/TD noted as optional.
