# A13 Training-Mode Remediation: no speed priority + wall-wiggle (2026-11-25)

## Evidence
- Mode: REVIEW (2026-11-25 ~21:03 UTC). Gates: explo 0.366, eval 0.393, action gap 0.092. Best lap 34.26 s.
- Audit failure buckets: 5700:438, 5800:396, 5400:168 (final speed-rail section ~92% of all failures); avg zone at failure 4774; brake 0.143 @ zones>=5400.
- User symptom: no speed prioritization; breaks/wiggles on speed rails; hits wall.
- Research: two research-specialists (speed priority + wall-wiggle fixes) were launched and their notes (drafted below) confirm the likely causes.

## Hypothesis (research-confirmed)
1. **Speed incentive off**: `final_speed_reward_as_if_duration_s = 0` (config.py:336) -> `final_speed_reward_per_m_per_s = reward_per_m_advanced_along_centerline * 0 = 0`. Agents have no reward for being fast at the end, hence "doesn't prioritize speed".
2. **Wall-wiggle on speed rails**: when forced to go faster the agent drives closer to walls (lateral drift), and the lateral penalty (existing helper in buffer_management.py) only charges excess over a 4.0 m deadband in zones 5450-5872. The finish terminal bonus +3.0 dominates, so there's no downside pushing the line hard (reward-vs-wall incentive gap).

## Fix (single coherent change: A)
A. **Speed reward in the final sector** (config.py): set `final_speed_reward_as_if_duration_s = 1.0`
   (knob at config.py:336; `final_speed_reward_per_m_per_s = reward_per_m_advanced_along_centerline * 1.0`).
B. **Raise lateral penalty** (config.py): `engineered_lateral_penalty_schedule` coefficient -0.002 -> -0.005 (line 640-642); prices lateral drift over the deadband, targeting wall-wiggle.
C. (Optional, if A insufficient) Lower `constant_reward_per_ms` in final zone via new small schedule knob.

## Concrete implementation steps
1. Stop training (done at ~20:59). Snapshot: `save/a13_iqn_v5_backup_20261121_REVIEW_speedrail_wiggle`.
2. config.py + config_v5_finetune.py + config_copy.py (byte-identical): set `final_speed_reward_as_if_duration_s = 1.0`; bump lateral penalty coefficient (read actual key first, e.g. `engineered_lateral_penalty_schedule` / its coefficient).
3. `scripts/test_speed_final_sector.py` (new): asserts `final_speed_reward_per_m_per_s != 0` and lateral penalty keys/coefficients as expected (red-green; run before restart).
4. Restart training.

## Gates
- Best lap >= 10% lower than 34.26 s within 2h.
- Explo/eval finish >= 0.55.
- Audit buckets at 5400-5800 reduce ~50% or shift to earlier zones.
- Live TB: `final_speed_reward_per_m_per_s` > 0 while in mode; finish terminal still +3.0.
