# A13 v5 REVIEW remediation (2026-11-26 18:00 local)

Status: second consecutive degraded 2h check -> `REVIEW`. Training STOPPED,
schedule OFF, failed run snapshotted. This plan supersedes
`docs/A13_FULL_AUDIT_REMEDIATION_20261126.md` for this REVIEW only.

## Verdict

**Hold the known-good 19 Nov v5 checkpoint. Do not resume this run, do not
promote the endstall checkpoint, and make no config edits.**

This is not a repeatable config regression and not the 10M LR step. The decline
is policy erosion under continued training from an already-good checkpoint,
coincident with a one-off replay-buffer refill and a pre-existing exploration
knot. The best v5 evidence remains 34.240 s at frame 7,507,046. No v5 policy has
beaten v2's 32.330 s.

## Evidence

Internal audit (TensorBoard, logs, checkpoints, all re-measured this turn):

1. Config provenance. All three files byte-identical (`SHA-256 05E4C65B...C0CB`)
   and functionally equal to `save/a13_iqn_v5/best_runs/A13_34_240/config.bak.py`
   on LR, epsilon, freeze, final-speed reward, cutoffs, curriculum and corridor.
   Lateral-penalty keys are now explicitly `[(0, 0.0)]`, which the code skips.
2. LR knot excluded. Interpolation is continuous (`utilities.py:92-118`); LR is
   already 4.84e-5 at 9.95M, rising toward the 10M 5e-5 knot. The decline began
   at ~8.50M, 1.5M frames earlier. No cut at 10M.
3. Onset pinned to ~8.50M frames (13:05-13:12Z / 14:05-14:12 local). 250k-bin
   explo finish 0.596 -> 0.288 -> 0.145 across 8.45-8.60M; share of failures
   reaching zone >=5700 rises 0.177 -> 0.414 -> 0.671 in the same bins. The
   13:00Z healthy check (frame 8,422,686) was genuinely pre-onset.
4. What changed at onset: `epsilon_schedule` knot `(8_500_000, 0.12)` (TB epsilon
   0.119 at 8.50M), replay buffer reaching 500k at 8.50M (63k at 7.97M, 458k at
   8.42M), and an off-track spike (115 vs 12-30 typical). No config edit, no
   curriculum rebuild, no traceback, no reconnect churn.
5. Failure mass moves to the final sector: zone 5820-5860 share 0.082 at 8.65M
   -> 0.706 at 9.65M. IQN quantile std falls 0.26 -> 0.15 and TD 0.515 -> 0.177
   while loss/test falls to 0.645. Low/equal losses do not rule out erosion.
6. Policy moved materially: advantage-head cosine similarity 0.924 and 0.851
   between 19 Nov and endstall over 74,515 extra batches (vs 0.9983 in the
   2026-11-12 collapse). Best lap never improved below 34.17 s.
7. Caveat (counter-evidence): v2 carried the same 8.5M epsilon knot and the same
   LR knots, dipped to 0.012 finish at 8.8M, then recovered to 0.701 and 32.32 s
   by 9.995M. We stopped 80k frames short of 10M, so a v5 recovery past 9.92M
   under healthy LR was never observed. Healthy v5 at 7.5M itself had finish
   0.18 and stall 0.545, so dips of this size are not unprecedented here.

External research (independent lane, cited in its own report):

- Plasticity loss / primacy bias and replay-distribution shift explain falling
  completion with low/equal losses (Klein et al., survey, 2024/2026; Zhang et al.,
  RECALL, TMLR 2023). Confidence high for mechanism class, medium for this case.
- Action gap is a useful in-house early warning but is NOT a literature-validated
  IQN collapse metric; its fall is consistent with both bias correction and
  reduced exploration (Bellemare 2016; Farahmand 2011; Dabney 2018).
- Best-supported remedy is periodic evaluation with model selection by
  evaluation return, not training loss or a flat lap-time statistic (SB3 Tips
  and Tricks; Patterson et al., JMLR 2024). Confidence high.
- Rebalancing replay toward successful laps / near-finish failures is supported
  only analogically and carries primacy-bias risk; do not re-add shaping
  penalties and do not freeze the policy head as a first move.

Both lanes independently put "restore and hold the best evaluated checkpoint"
first and reject unvalidated knob changes.

## Decision

| Item | Decision |
|---|---|
| Failed run | Keep `save/a13_iqn_v5_backup_20261126_1800_REVIEW_endstall` and TB backup as evidence; never overwrite |
| Deliverable | Restore the seven checkpoint files from `save/a13_iqn_v5_backup_20261119_finalseed` (frame 7,507,046, best 34.240 s) into `save/a13_iqn_v5` |
| Config | No edits. All three files stay at hash `05E4C65B...C0CB` |
| Rejected | Re-adding lateral penalty, final-speed reward, policy-head freeze, lowered LR, launch-assist 40, curriculum 320, changing the 8.5M epsilon knot |
| Mode | Stay `REVIEW`, `enabled=false`, schedule OFF. Do not clear `consecutive_degraded` |
| Resume | Only under a new, separately validated hypothesis with an evaluation gate. A plain `start training` would resume the erosion and must be flagged, not silently accepted |

## Gates / falsification tests

1. Resume-from-endstall (cheapest decisive test, run OFF the deliverable):
   continue the endstall snapshot past 10.5M with identical config. If explo
   finish recovers to >=0.45, final-sector stall share falls to <=0.25 and best
   lap drops below 34.17 s, the erosion verdict is false and 8.5M-9.9M was a
   normal phase.
2. Known-good re-evaluation: 20 greedy line starts from the 19-Nov checkpoint.
   If finish rate <=0.30 and best lap worse than 34.17 s, the ranking changes.
3. Epsilon A/B: only the 8.5M knot changed (0.12 vs 0.03), same seeds, 20 line
   starts each. No difference means the onset coincidence was noise.
4. Overfitting falsifier is already closed: loss/test, IQN quantile std and TD
   all moved as the erosion mechanism predicts.

## Rollback

The restore is reversible: the pre-restore `save/a13_iqn_v5` state is preserved
in the endstall backup. If a future validated experiment needs the eroded net,
copy it back from `save/a13_iqn_v5_backup_20261126_1800_REVIEW_endstall`.

## Authorized continuation / falsification run (2026-11-26 18:38 local)

After this REVIEW hold was established, the user authorized "fix if needed and
continue training". Both research lanes had already rejected every config knob
as unvalidated, so **no config fix was applied**. All three files remain at
hash `05E4C65B...C0CB`.

Instead the run was continued exactly where it stopped, from the preserved
endstall snapshot at frame 9,951,614 (the check's 9.92M was a lagging TB
sample). This is falsification test #1 above, run off the deliverable:

- Live `save/a13_iqn_v5` staged byte-identically from
  `save/a13_iqn_v5_backup_20261126_1800_REVIEW_endstall`.
- The 19 Nov known-good deliverable remains intact at
  `save/a13_iqn_v5_backup_20261119_finalseed` (frame 7,507,046, best 34.240 s)
  and is the rollback target if the gate fails.
- `train_mode/falsification_baseline_20261126.json` records the TB wall-time
  marker so only the resumed segment is measured.
- `scripts/falsification_gate_20261126.py` evaluates the pre-registered gate:
  frames >= 10,500,000, explo finish >= 0.45, final-sector stall share <= 0.25,
  best lap < 34.17 s. Running it is read-only.
- `scripts/test_falsification_continuation_20261126.py` is the red-green staging
  gate (failed before staging, 5/5 after).
- State is back to `TRAINING` with the 2h schedule enabled; alert flags are
  still null. Starting re-armed the schedule via `start_real_run.ps1`.
- Full suite: 28/28 passed.

Early numbers in the resumed segment are refill artifacts (empty replay buffer
on every restore), not evidence either way. Do not judge before the frame gate.
For this experiment the frame gate supersedes the normal 2h degraded rule: a
degraded automatic check during refill is expected and must NOT be treated as a
reason to stop. Only the gate above decides.

If the gate FAILs: stop, restore the seven files from the 19 Nov backup, return
to `REVIEW`, and keep the endstall segment as evidence. If it PASSes: the
erosion verdict is falsified and a new plan is required before promoting any
checkpoint, since best lap still must beat 32.330 s.

### Result: FAIL (2026-11-26 19:02Z)

The 19:01Z 2h check was degraded (explo 0.098, eval 0.086, stalls 0.686, gap
0.068, best 34.54 s) at frame 10,827,485. The read-only gate confirmed all
three gate conditions failed well past the 10.5M threshold, after the replay
buffer had refilled, so this is not a refill artifact:

| Gate | Required | Observed |
|---|---|---|
| Frames | >= 10,500,000 | 10,827,485 |
| Explo finish rate | >= 0.45 | 0.097 |
| Final-sector stall share | <= 0.25 | 0.687 |
| Best lap | < 34.17 s | 34.54 s |

v2-style recovery did not happen. The erosion verdict stands: continued
training from the 19 Nov checkpoint cannot be recovered by simply running
longer. Actions taken: training stopped (0 python, 0 games, 0 ports), schedule
disabled, continuation end state preserved at
`save/a13_iqn_v5_backup_20261126_1900_falsification_fail` and
`tensorboard/a13_iqn_v5_3_backup_20261126_1900_falsification_fail`, live save
restored byte-for-byte from the 19 Nov backup (frame 7,507,046, best 34.240 s),
state back to `REVIEW`, full suite 28/28. No config edits. No record alert sent.

## Edit history

- 2026-11-26 18:00: created after the second degraded check.
- 2026-11-26 18:38: authorized continuation from the endstall snapshot added.
- 2026-11-26 19:03: gate FAIL recorded, run stopped and hold restored.
