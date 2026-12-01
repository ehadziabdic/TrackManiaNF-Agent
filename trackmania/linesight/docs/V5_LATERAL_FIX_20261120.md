# V5 final-sector lateral penalty fix

Date: 2026-11-20.

## Why the previous experiment was stopped

The 2026-11-19 final-corner seed span failed. By the 03:00 hourly check it had
a 17.4% finish rate and 62.2% of non-finishes still stalling in zones
5,820-5,860, worse than the 58.9% pre-change baseline. The car was visibly
drifting toward the final straight's left barrier. Brake duty was healthy, so
the brake tax was not the cause.

## What changed

1. Stopped the failed run and preserved its state in
   `save/a13_iqn_v5_backup_20261120_finalseed_failed`.
2. Restored the pre-seed weights, optimizer, scaler, stats and curricula from
   `save/a13_iqn_v5_backup_20261119_finalseed`.
3. Restored the pre-seed config from
   `config_files/config_archive/config_v5_20261119_0012_start.py`, removing the
   20% final-seed span.
4. Added a graded final-sector lateral penalty:
   - `engineered_lateral_penalty_schedule = [(0, -0.002)]`
   - zones 5,450 to 5,872
   - 4 m deadband
   - `state_float[62]`, the car-frame lateral component of the vector to the
     next look-ahead zone center, measured in metres.
5. Kept the brake tax unchanged at -0.05 in zones 5,050 to 5,450 and kept the
   final-straight corridor unchanged.

## Reward sizing

A clean lap within 4 m of the line pays zero. A persistent 8 m offset pays
`-0.002 * 4 * 211 = -1.688` over the final 422 m at about 40 m/s. A 15 m
offset pays about -4.6, still below the -6 off-track cliff. This prices the
lateral error that the old reward did not price except at the wall.

## Tests

`scripts/test_lateral_penalty.py`: 7 tests, all passing.

They cover zero inside the deadband, linear cost beyond it, both left and
right offsets, inert zones, zero coefficient, nonfinite features, bounded total
cost, and config pins including an unchanged brake tax. All remaining test
scripts pass as well.

## Resume decision

This is a controlled resume from the best pre-seed v5 weights, not a new
route. The reward change is small and local to the final sector; the rest of
the recipe, the line, the corridor and the network are unchanged. If the stop
gates trigger again, restore `save/a13_iqn_v5_backup_20261119_finalseed`
rather than troubleshooting this run.

## Stop gates

- Finish rate falls more than 10 percentage points over 200k frames.
- Brake duty in 5,050-5,450 falls below 0.06.
- `td_error_mean_mean` stays above 0.8.
- Final-sector stall share fails to improve from the 58.9% baseline.
