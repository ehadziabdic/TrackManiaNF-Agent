# v5 lateral-penalty resume collapse: validated fix (2026-11-20 23:00)

## Status
Implemented, tested (red-green), checkpoint restored, relaunch pending verification.
Stopped run and its state were preserved at `save/a13_iqn_v5_backup_20261120_2201_regressed`.

## Symptom
Two resumes of the v5 lateral-penalty recipe showed a strong first hour then a
rapid finish-rate collapse:
- 03:20 attempt: 38.5% explo, then an unlogged exit (best 33.91 s).
- 20:03 relaunch: hour 1 = 524/932 = 56.2% explo, hour 2 = 31/376 = 8.2% explo,
  eval 8/94 = 8.5%. Final stalls actually improved (29.1% -> 16.9%), brake duty
  stayed healthy (0.136 -> 0.170), loss/TD kept falling. No tracebacks.

## Root cause (confirmed by two independent research streams)
The graded lateral penalty (-0.002/m beyond 4 m in zones 5450-5872) changed the
value target, but the restored value net was refit far too fast.

Math (`from_exponential_schedule` is exponential between sorted knots):
- Resume frame = 8,131,347 (snapshot `20261120_043536`), between the 7.5M knot
  (1e-5) and the 10M knot (5e-5).
- LR at resume = 1e-5 * exp(ln(5) * (8.131-7.5)/2.5) = **1.5e-5**,
  rising to **3.2e-5** by 9.3M frames.
- The config's protective knot (12.9M -> 1e-6) belongs to an older lineage and
  sits ~4.8M frames past this resume, so it never fired.
- That is 15-30x the intended 1e-6 recovery rate.

Supporting evidence from the internal audit (TB `a13_iqn_v5_3`):
- During the 20-min empty-buffer refill, zero batches ran and finish rate was
  70.4%, so the lateral reward itself did not immediately break behaviour.
- Once learning started, V-head gradients grew 2.8x while A-head stayed flat;
  loss/TD fell while finish rate collapsed. Clean value-target shock, not
  divergence, plasticity loss, epsilon, or curriculum shift (all ruled out).
- Dose response: the 03:20 attempt at half the LR (1.0e-5 to 1.5e-5) collapsed
  slower and shallower. Higher LR gave a faster, deeper collapse.

## Fix (config-only, both changes reversible)
Applied to `config.py`, `config_v5_finetune.py`, `config_copy.py` (all kept
byte-identical, hash 3F14BF77...):
1. Replaced the late LR knots so LR is pinned to 1e-6 across the resume point
   and the 2-3 h validation window, then ramps gently:
   `7.5M -> 1e-6`, `9.6M -> 1e-6`, `10.5M -> 3e-6`, `12M -> 5e-6`, `15.5M -> 5e-6`.
2. `policy_head_freeze_batches = 5000` (~20 min of partial A-head freeze so the
   value head re-fits before the policy moves).

Left unchanged: epsilon schedule, `first_action_perturbation_probability = 1.0`,
lateral penalty (-0.002, 5450-5872, deadband 4.0), brake tax (-0.05, 5050-5450).
Rationale: epsilon was already ~0.11 during the 70% phase, and stalls improved
with the lateral penalty, so it is worth keeping while the value re-fit is slowed.

## Verification done
- `scripts/test_resume_recovery_config.py` (new): failed 0/3 before (1.5e-5,
  4.26e-5, freeze 0), passes 3/3 after.
- Full suite: 24/24 test files pass, 0 failures. Lateral penalty 7/7, freeze 4/4.

## Checkpoint restore
Restored weights1/2, optimizer1, scaler, accumulated_stats from
`save/_snapshots/a13_iqn_v5/20261120_043536` (frame 8,131,347, best 34.24 s) into
`save/a13_iqn_v5`. Kept the latest curriculum_0/1.pkl (more coverage; curriculum
shift was ruled out as a cause).

## Stop/go gates (evaluate from buffer >= 250k and first batches, ~20 min in)
| Metric | GO | STOP |
|---|---|---|
| Explo finish, rolling 200 races | >= 0.40, ideally >= 0.55 | < 0.30 for two consecutive 30-min windows |
| Eval finish, rolling 100 races | >= 0.40 | < 0.25 for two windows |
| Stall share of non-finishes, 5820-5860 | <= 0.30 by hour 2 | > 0.50 for two windows |
| Brake duty 5050-5450 | 0.10 - 0.20 | < 0.06 or > 0.35 |
| loss / loss_test | both < 500, ratio < 1.2 | ratio > 1.5, or either > 3x 30-min trailing median |
| mean_action_gap_A13, non-finishers | >= 0.12 | < 0.08 for two windows |
| td_error_mean_mean | < 0.35 | > 0.8 |
| V-head weight L2 drift from resume | < 0.003 over 2 h | > 0.005 |
| grad_norm_V_head_mean | < 2x resume | > 2.5x |

## Rollback / fallback
If the pinned-LR resume still degrades past the gates: stop, restore snapshot
`20261120_043536`, and (A) A/B test with `engineered_lateral_penalty_schedule =
[(0, 0.0)]` under the same safe LR to confirm the reward is the target-shock
source; if confirmed, restate the penalty as potential-based shaping
(`Phi(s) = -0.002 * max(0, |state_float[62]| - 4)`, zero at terminal, folded into
`buffer_management.get_potential`), or (B) start a fresh from-scratch v5 lineage
with the lateral penalty active from frame 0 (7-8 h, most robust). Persisting the
replay buffer is a structural improvement, not an hours-scale fix: stored rewards
would still need relabelling and 500k image transitions are ~17 GB.

## Research sources
Internal audit: `ml-engineer` (config/TB/code dose-response).
External: Nikishin 2022 primacy bias, Asadi 2023 optimizer reset, Dohare 2024
plasticity, Li 2023 overfitting regulation, Ng 1999 potential-based shaping.
