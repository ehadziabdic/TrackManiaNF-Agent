# Training Mode (A13)

This is the editable base config for the Training Mode. Everything here is
plain rules; the orchestrating scripts live in `Trackmania\linesight\scripts\`
(`train_mode_check.py`, `train_mode_control.ps1`, `train_mode_state.py`,
`train_mode_audit.py`).

## Modes

- **Manual start**: the user says `start training`. The driver runs
  `scripts\start_real_run.ps1`. That script now also calls
  `train_mode_control.ps1 -On`, which enables the mode and arms the 2h schedule.
- **Manual stop**: the user says `stop training`. `scripts\stop_real_run.ps1`
  kills the run and calls `train_mode_control.ps1 -Off`, disabling both.
- The user only ever has to say start or stop. Everything else is autonomous.

## State

All runtime state lives in `Trackmania\linesight\train_mode\state.json`:

```json
{
  "enabled": true,
  "started_at": "YYYY-MM-DDTHH:MM",
  "reference_best_lap_ms": 32330,
  "mode": "TRAINING",
  "consecutive_degraded": 0,
  "alerted_v2": null,
  "alerted_ghost": null
}
```

`alerted_v2` / `alerted_ghost` are one-shot flags. Start/stop must NOT clear
them, so a record is announced only once even across restarts.

## Scheduled check (every 2 hours)

The Windows task `A13 Training Mode 2h Check` runs
`scripts\train_mode_check.py` every two hours. The older OpenChamber task
`b1513b28-709b-4462-85ae-293027960f56` may also fire; the check skips a second
run inside 90 minutes, so two schedulers still give an effective 2h cadence.
Use `--force` to run an immediate check regardless of that window. Control the
whole thing with:

```text
powershell -File scripts\train_mode_control.ps1 -On
powershell -File scripts\train_mode_control.ps1 -Off
powershell -File scripts\train_mode_control.ps1 -Status
```

It:

1. Verifies the trainer is still alive. If training is stopped on purpose, the
   check is a no-op for actions (state is cleared, the 2h task is kept off).
2. Computes from TensorBoard (`tensorboard\a13_iqn_v5*`) + joblib stats:
   - `best_lap_ms` (min of `explo_race_time_finished_trained_A13` this run)
   - `best_lap_2h_ms` (min of lap finishes in the last 2h)
   - `delta_to_v2_s` / `delta_to_ghost_s`: always compare with v2 (32.330 s) and the PB ghost (31.430 s),
      `est_hours_to_v2` / `est_hours_to_ghost`: hours to each target from an improving trend,
      `beat_v2` / `beat_ghost`: crossing flags for Telegram alerts
   - finish rates: `explo` (`explo_race_finished_trained_A13`), `eval`
   - brake duty: `brake_duty_fly_window_A13` in zones 5050-5450 (mean)
   - stalls: share of non-finishing zone-marks in 5820-5860 (plan-consistent)
   - `loss_test_ratio`, `action_gap`, `td_error_mean_mean`
3. Appends one row to `train_mode_checks.jsonl` (full evidence) and prints a
   short report line to chat.

## Degradation rule

Degraded = two consecutive 2h checks, each with `est` degraded:

```text
degraded(check) = (explo < 0.45) AND (eval < 0.35)
              OR (best_lap_2h trend is flat/negative AND best_lap_ms > 34000)
              OR stalls > 0.45
              OR brake_mean < 0.06
              OR (loss_test_ratio > 1.5)
```

If two consecutive checks are degraded, the mode enters `REVIEW` and the
loop below runs.

## Anti-flapping / escalation (research-informed)

A loop that stops and restarts every 2h can flap. Two guards:

- **Hysteresis**: only act after 2 consecutive degraded checks, and do not
  re-enter REMEDIATION for the same degraded state until at least one healthy
  check occurs.
- **SGD-ER style escalation**: if a remediation plan fixes the issue and a
  restart shows degraded again quickly, escalate to a longer backoff (double
  the checkpoint horizon) instead of re-planning; cap restarts per 6h window.
- Early warning (optional, off by default): a **CUSUM on loss/TD telemetry**
  against a rolling baseline can flag drift before behavioural collapse.

## Remediation loop (when degraded)

1. Stop with `scripts\stop_real_run.ps1`, which disables the schedule
   automatically. Snapshot the save folder.
2. Audit: `scripts\train_mode_audit.ps1` produces a short problem statement
   (which zones fail, brake duty at failures, observed trajectory).
3. Deep research with independent research-specialists, find verified fixes.
4. Write the implementation plan (`docs\TRAINING_MODE_REMEDIATION_PLAN_*.md`),
   validate it with a plan-validation subagent, then implement + red-green
   tests where useful.
5. Restart with `scripts\start_real_run.ps1`, which re-arms the 2h schedule
   automatically, then resume the loop (step 2 if it degrades again).

## Telegram

Two automatic, one-shot alerts are sent via
`C:\Users\eminha\.config\opencode\scripts\tg-send.ps1`:

- the first best lap below **32.330 s**: beats the frozen v2 record
- the first best lap below **31.430 s**: beats the user's PB ghost

Each fires once, is recorded in `state.json` (`alerted_v2`, `alerted_ghost`),
and survives start/stop. No other routine messages. Telegram is used for a
human decision only when a destructive remediation needs confirmation.

## How to add things

Tell me what to change; I will edit this file.

---

Edit history:
- 2026-11-25: created.
- 2026-11-26: start/stop now own the schedule; dual v2/ghost comparison,
  one-shot Telegram record alerts, 90-minute dedupe with `--force` override.