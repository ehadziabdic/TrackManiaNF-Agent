# V5 final-sector audit and fix plan

Date: 2026-11-19.

## Evidence from 20 greedy line-start rollouts

Output: `logs/telemetry_v5_before_fix.jsonl`.

| Measure | Result |
|---|---:|
| Rollouts | 20 |
| Crossed arch | 1 of 20 (`end_reason=finished`) |
| Crossing time of that lap | 107.76 s, at 0.387 m/s |
| Reached zone 5,800+ | 2 of 20 |
| Failures earlier than zone 5,400 | 14 of 20 |
| Off-track termination | 1 of 20, at zone 5,452 |
| Best final-sector steering/track | x 379.6 to 357.5, more than 20 m lateral sweep |

The single lap that was counted as finished crawled across the arch. It arrived
in the final sector at about 34 m/s, repeatedly braked, steered left from
x≈379.6 to x≈357.5, and then sat at the left barrier with 0.3 to 0.5 m/s. The
car was 11.9 m from the finish centre at the stop. The arch may have registered
the crossing, but this is not a usable lap.

## Reference comparison

The user's 31.430 s PB ghost on the same line:

| Zone | Reference speed | Reference x |
|---:|---:|---:|
| 5,000 | 119.2 m/s | ~368 |
| 5,355 | 120.8 m/s | ~368 |
| 5,650 | 120.8+ m/s | ~368 |
| 5,715 | 134.2 m/s | 368.1 |
| 5,767 | 140.5 m/s | 368.2 |
| 5,823 | 140.8 m/s | 368.2 |
| 5,851 | 139.6 m/s | 368.2 |

The line itself stays near x = 368 throughout the final sector. The hard
lateral excursion is an agent deviation, not a feature of the reference line.

## Historical fix already present

The old finish-line failure was addressed by:

1. moving the line's lateral coordinate toward the reference lap
   (`ext4` to `ext5`), with a 200-zone blend;
2. making the right edge of the final-straight corridor follow the line while
   keeping the measured physical left barrier at x = 356;
3. making early termination costly enough that failure did not pay better than
   finishing.

The v5 line was built from the user's PB ghost and passed the installer gates,
so the first part is already present. The hard excursion to x≈357.5 is still
inside the x≥356 corridor: this is a wall stall, not a corridor violation.

## Historical brake-tax evidence

The earlier project changed the brake tax from the final gate approach
(zones ≥ 5,680) to the fly window 5,050 to 5,450 because the reference lap
braked heavily from 5,680 onward as part of its finishing technique. The older
window taxed the correct behaviour and was removed. The current symptom is
different: the v5 PB reference never brakes in the final sector; it accelerates
from 118 to 141 m/s, while the agent crawls at 2 to 34 m/s.

## Research conclusion

Increasing the brake penalty globally is not justified:

- it is a non-potential, action-conditioned reward and may change the optimal
  policy (Ng, Harada and Russell, ICML 1999);
- strong deceleration penalties in racing have caused overshoot and DNFs;
- the current final-corner failure is too much late braking plus steering into
  the barrier, so removing more braking can make the corner worse;
- reward magnitude should not be increased without a better control signal.

The safer candidate mechanisms are:

1. seed states near the final corner so the terminal value region is trained;
2. add a speed-based potential signal with correct terminal handling;
3. use a small, gated final-sector control incentive only if (1) and (2) fail;
4. keep the current corridor; do not tighten it around x = 357.5.
