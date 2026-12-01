# ALT line audit and fallback decision

Date: 2026-11-19.

## Scope

WR v2 used the ALT Wirtual 28.080 s shortcut line, `A13-Race_0.5m_cl_wr2.npy`.
The audit covers the ghost, the built line, the reward pipeline, the curriculum,
the replay/experience flow, and the measured rollout evidence. It also records
two independent subagent reviews: action-labeled replay is available in the
ghost, but it does not replay through the current simulator.

## Line and ghost facts

| Item | Measurement |
|---|---:|
| Ghost time | 28.080 s |
| Ghost records | 311 at 100 ms |
| ALT line rows | 2,474 |
| ALT line length | ~1,236.05 m |
| Finish | zone 2,493 |
| Ghost / line height | same source, max meaningful deviation reported separately |
| Lip approach speeds | 49.5 m/s at zone 1,900, 15.8 m/s at zone 2,010, 16.5 m/s at zone 2,010 |
| Ghost actions | 97 control entries: Accelerate, Brake, SteerLeft, SteerRight |
| Action mapping | 1:1 with the 12 discrete actions |

## Measured policy performance

| Evidence | Result |
|---|---:|
| WR v1 from scratch, Axell line | 0 finishes |
| WR v2 pre-collapse, ALT | 73 exploration finishes, 12 evaluation finishes, all from/via seeded midline states; zero from line |
| Greedy 20-rollout test, 2026-11-17 05:05 snapshot | 0/20, max zone 292 |
| Greedy 20-rollout test, 2026-11-18 02:26 snapshot | 0/20, furthest observed zone 2,057 |
| Akt restart after resume | 0/7,886 exploration, 0/1,971 evaluation |
| ALT ghost replay through simulator | 0/3, trajectory diverged in the first seconds |

The ghost replay inputs were converted into `.inputs` with an exact digital
mapping and tested with the existing `telemetry_driver.py --replay` path. It is
not sufficiently reproducible for behavioural prefill under the current 50 ms
action step. This blocks the proposed E2 injection experiment without changing
the action cadence or recording a new ALT reference under the project control.

## Why the restart did not rescue it

The persistent curriculum saved and restored successfully. It crashed the
resume path less, but it could not recover the lost 500k-transition replay
history. The restarted run began with an empty pool at a late learning-rate
knot and still did not produce a finish after thousands of attempts.

## Decision

ALT is not a viable path to a quick deliverable under the approved scope:

- no from-line finish was ever observed;
- the ghost’s input track is not a reliable simulator replay in the current
  environment;
- no implementation of the blocked imitation experiments can be validated;
- the user’s normal-route 31.430 s ghost is a stronger, already prepared fit:
  author medal is 31.700 s, and v4 previously demonstrated that the normal
  route can be learned with the same recipe;
- the frozen v4 result is preserved, and the user asked to fall back to v5 if
  ALT did not outperform it.

Therefore ALT is stopped and not deleted. `save/a13_iqn_wr_v2` remains the ALT
checkpoint archive; `a13_iqn_wr_v2` is not a route to the new lap.

## Fallback implementation

The fallback is `config_files/config_v5_finetune.py`:

- line `maps/A13-Race_0.5m_cl_v5.npy`;
- normal-route reference: user's 31.430 s ghost, author medal 31.700 s;
- fresh lineage `save/a13_iqn_v5`;
- v5 line already passed installer and config test gates;
- launch through `scripts/start_real_run.ps1` with `config_v5_finetune.py`
  copied to `config.py`.

## What remains useful

- The curriculum persistence implementation is retained because it applies to
  every future lineage.
- The ALT ghost `.inputs` converter and tests remain as diagnostics and for any
  future action-cadence experiment.
- The ALT reference and run archives remain on disk.
