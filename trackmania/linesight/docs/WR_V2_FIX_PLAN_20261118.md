# WR v2 fix plan: restore the best WR v2 policy and remove the first-action lottery

Date: 2026-11-18.
**Superseded by `docs/WR_V2_REWRITE_PLAN_20261118.md`. The 05:05
snapshot restore was measured as worse than the 02:26 candidate, and this plan
does not include curriculum persistence. Keep this file only as provenance.**

## What failed

WR v2 ran for 6.69 million frames. Its own rollouts produced finished laps,
but the policy collapse visible in the run was from the task chain:

- 66 exploration finishes and 10 evaluation finishes, all from curriculum
  states, never from the start line.
- Zero finishes from the post-resume evaluator and zero in the last 1,000
  exploration events.
- Lap times flat around 46 to 50 s.
- Mean action gap remained near 0.014 after the final hour.
- Coverage reached 96% of the ALT line, so the issue is not simply missing the
  track end.

The resumed run was not a clean continuation of the pre-collapse state in a
behavioral sense: the curriculum ladder is constructed online and is not
present in the checkpoint, so a fresh process climbs from low states again.
The 2026-11-17 05:05 snapshot is therefore the appropriate starting artifact,
not the 2026-11-18 02:26 degraded overwrite.

## Evidence

| Comparison | Result |
|---|---|
| v4, same from-scratch recipe, normal route | `first_action_perturbation_probability = 0.0`, 707 exploration finishes |
| WR v1, WR shortcut line | `1.0`, zero finishes from the line |
| WR v2, ALT line | `1.0`, zero finishes from the line |
| WR v2 latest 1,000 events | 0 finishes |
| WR v2 in 2026-11-17 04:00 to 05:20 | 17 exploration finishes |
| v2 route measurement | 35% line starts preserved |

The v4 history is the controlled comparison. Its code differed in the route
and the run name, and in the first-action lottery. Every other recipe value in
the v2 file matches the v4 final configuration, including memory schedule and
takeoff/boost seed fractions.

## Mathematical impact

The action space has 12 entries. A uniform first-action lottery picks the
straight-ahead reference action at probability 1/12. It preserves the policy's
ordinary action thereafter but makes 11 of every 12 line starts depart from the
reference before the value function can apply. Launch assist can force
forward motion but cannot recover a bad initial direction. The expected metric
of a greedy, deterministic route cannot be improved by exchanging the exact
first action for an action from a 12-way uniform distribution.

This plan changes no reward weights, no corridor, no line and no curriculum
fractions.

## Plan

1. Pin the new first-action value to 0.0 in the WR v2 config and its test.
2. Restore the pre-stop 05:05 checkpoint from
   `save/_snapshots/a13_iqn_wr_v2/20261117_050537`.
3. Keep the 2026-11-18 02:26 intermediate checkpoint intact in the snapshot
   folder; it is not deleted.
4. Relaunch the normal v2 configuration, forcing no resume across a route or
   reward change. This is a same-line, same-reward resume from the strongest
   saved policy.
5. Verify the runner and checkpoint after launch.

## Risks and limits

- Turning off the perturbation removes a deliberate anti-loop mechanism. It is
  now rejected because v4's 0.0 run produced the only from-scratch finishes on
  this map family, and both WR lines using 1.0 failed the same way.
- The curriculum ladder still starts fresh in a new process, so evidence will
  not appear immediately as full-lap finishes. The key early signal is whether
  line-start episodes survive long enough to become finished laps; the stale
  result to avoid is 66 mid-track finishes with none from the line.
- This does not claim that the first-action change guarantees a 32 s lap. It
  is one controlled correction, based on the complete v1/v4/v2 history.

## Verification

- Red test failed before the config value was changed, and passes after.
- All remaining test scripts pass against the restored config.
- Configuration, checkpoint weight identity and launcher processes are checked
  before declaring the run live.
