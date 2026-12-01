# V5 final-sector implementation plan

Date: 2026-11-19. Supersedes the speculative “increase brake penalty” idea.

## Evidence used

1. `logs/telemetry_v5_before_fix.jsonl`: 20 greedy line-start rollouts on the
   saved v5 policy. One technically crossed the arch after 107.76 s and 0.387
   m/s. Two reached zone 5,800+. The crossing lap dropped from 34 m/s at zone
   5,801 to a stall at x≈357.5 against the left barrier. The other reaching
   lap stopped at zone 5,861.
2. TensorBoard and the independent audit: v5 reached 33% exploration finishes
   overall and had a 34.24 s best lap, but 64.6% of rollouts reached zones
   5,820-5,900 and stalled. Non-finish median was zone 5,848, 24 m short.
   Health-filter rejections near the finish were left of the line (mean x
   361.6) and frequently airborne.
3. The user's 31.430 s ghost holds 118 to 141 m/s from zone 5,000 through the
   arch and remains near x≈368.
4. Historical project record: the brake tax was moved away from zones 5,680+
   because that window taxed the reference lap's own finishing technique.
   Increasing it in zones 5,050-5,450 previously created a collapse chain:
   brake duty fell below about 6.5%, the car flew the descent, landed 5 to 15
   m off line, and took the off-track cliff near the finish.
5. External research: per-action brake penalties are non-potential shaping
   (Ng et al., ICML 1999), are hackable (Skalse et al., NeurIPS 2022;
   Karwowski et al., ICLR 2024), and can worsen corner overshoot. Seeding near
   the problematic terminal region is the lowest-risk intervention because it
   changes the initial-state distribution only, not the reward or the policy.
6. Independent internal audit: the lateral error in the final sector is
   unpriced except as a -6 cliff. It proposes a graded lateral penalty as
   the second-line reward fix, but also agrees not to touch the brake tax.

## Decision

Reject “increase brake penalty now”.

Implement the reversible, reward-invariant first step: **final-corner seed states**.
Do not change reward weights, brake tax, the corridor, the line or the network.

If final-sector seeding does not improve the final-zone stall rate on a 100 to
200 rollout holdout, the next experiment is the graded lateral penalty with a
4 m deadband, coefficient -0.002 per metre per action in zones 5,450-5,872.
That second step is a reward change and therefore requires a fresh from-scratch
lineage or a formally validated resume protocol. It is not bundled with this
change.

## Change set

### `config_files/config_wr_v2.py` and `config_files/config_v5_finetune.py`

Add a third seeded span, distinct from the takeoff and boost spans:

```
final_seed_map_substring = "A13-Race"
final_seed_zone_range = (5750, 5872)
final_seed_spawn_zone_range = (5750, 5770)
final_seed_capture_spacing_zones = 1
final_seed_start_fraction = 0.20
```

The `finish_margin_zones = 50` rule rejects states from zone 5,772 onward, so
captures are effectively limited to 5,750-5,771. That is the last about 100 m,
which is exactly where the failure occurs. Spawn windows are capped at 5,770
for the same reason.

### `trackmania_rl/tmi_interaction/curriculum.py`

Add `final_seed_*` constructor arguments and helpers, include the new span in
`_in_seeded_span`, capture it with spacing 1, and add a 20% selection branch
before the general frontier/uniform pools. Add `n_final_seeded_starts` to the
summary and persistence counters.

### Integration

`game_instance_manager.py` constructs `Curriculum` with the new config fields.
No files outside the config and curriculum are changed in this step.

## Tests, written before code

`scripts/test_final_seed_curriculum.py` will pin:

- a final-span state is captured at every zone when spacing is 1;
- it is excluded from the generic frontier and uniform pools;
- 20% of starts choose the final-span pool and increment the new counter;
- spawn states are limited to zones 5,750-5,770;
- states beyond the finish margin are rejected;
- persistence round-trips the new counter and the final span;
- config pins: `run_name = a13_iqn_v5`, final span values, and unchanged
  `engineered_brake_penalty_schedule = [(0, -0.05)]` at zones 5,050-5,450.

## Validation gates

Baseline: 20 greedy line-start rollouts had 1/20 usable finish; 2/20 reached
zone 5,800+; best lap 34.24 s from training history; finish stall at zones
5,820-5,860 in 64.6% of v5_2 rollouts.

After implementation, re-run the same telemetry:

```
python scripts/telemetry_driver.py --checkpoint a13_iqn_v5 \
  --line-starts-only --rollouts 100 --port 8480 \
  --out logs/telemetry_v5_final_seed.jsonl
```

GO: final-sector stall share drops by at least 10 percentage points, and at
least 2 of 20 greedy line starts reach the arch under their own power in under
60 s. KEEP: finish rate and lap time do not regress. STOP/ROLL BACK: brake duty
in zones 5,050-5,450 falls below 0.06, off-track rate rises materially, or
finish rate drops by more than 10 percentage points.

## Why this can work without a reward change

The policy already reaches the last 50 m in 64.6% of training rollouts, so the
value function has examples of the segment only when the curriculum spawns
there. With no final-sector seed span, the last 100 m is structurally
under-sampled: `finish_margin_zones = 50` prevents captures there, and the
boost seed ends at 5,730. A third seed supplies the missing start-state
distribution. It cannot by itself prove a 31 s lap, but it directly targets
the measured failure mode and leaves the objective untouched.
