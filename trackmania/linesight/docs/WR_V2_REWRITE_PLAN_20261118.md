# WR v2 rewrite plan: measured candidate and persistent curriculum

Date: 2026-11-18. This replaces the assumptions in the earlier
`WR_V2_FIX_PLAN_20261118.md`.

## What changed after the checkpoint measurement

Both candidate checkpoints were evaluated greedily from the line, with 20
rollouts each:

| Candidate | Finished | Best / worst / near-best furthest zone | Verdict |
|---|---:|---|---|
| 2026-11-17 05:05 snapshot | 0/20 | max 292, median 92 | prefix amnesia; discard as the starting point |
| 2026-11-18 02:26 snapshot | 0/20 | max 2057, median around 1320 | materially better; prefix learned during the 01:40 run |

The old hypothesis that the 05:05 snapshot was "best" was wrong. The 02:26
snapshot is the best measured starting candidate, even though neither finishes.
The current `save/a13_iqn_wr_v2` folder was restored from that snapshot before
launch. The 03:02 run files are preserved in the 03:06 rotator snapshot and
were not deleted.

## What was implemented

1. `first_action_perturbation_probability = 0.0`. This remains in place as a
   configuration cleanup, not as the claimed fix. The v4 run used 0.0; both
   WR runs used 1.0. It is not treated here as sufficient.
2. Curriculum persistence:
   - `Curriculum.to_dict()` and `restore_from_dict()` encode zone numbers,
     speeds, raw `SimStateData` bytes and selection counters.
   - `save_to_file()` writes atomically through a temporary file.
   - `load_from_file()` leaves the current state untouched if the file does
     not exist or is invalid.
   - Each collector passes `save/<run_name>/curriculum_<process_number>.pkl`.
   - Adding a captured state rewrites the file atomically.
3. Fresh-start behavior remains unchanged when no state file exists.

## Why this is the highest-leverage change

Every restart currently discards the ladder. A checkpoint can therefore carry
the weights but not the learned data path that produced them, and a resume
inherits an empty prefix. The measured 05:05 checkpoint proves the effect:
weights capable of completing seeded suffixes could not complete even the
first 300 m. The 02:26 checkpoint proves the prefix recovers only after
additional from-line rollouts. Persisting the ladder makes future crashes or
restarts continue from the whole learned curriculum rather than a blank 60 m.
Resume still does not recover the already-lost ladder; this change preserves
the one created by the next run.

## Mathematical and empirical tests

- `test_curriculum_persistence.py` round-trips zones, speeds, raw state bytes,
  positions, last-capture markers, and every selection counter.
- A truncated/corrupt state file cannot replace an intact ladder.
- Existing code path returns no changes to normal selection semantics when
  persistence is absent.
- All remaining test scripts pass.

## What this plan deliberately does not claim

- It does not make the agent finish.
- It does not repair the deterministic anti-repeat policy.
- It does not seed from the ghost file. The ALT ghost carries positions and
  input timing, not reusable `.inputs`; it cannot directly replay actions.
- It does not change reward shaping, the corridor or the network.

## Decision gates and launch

Launch from the measured 02:26 candidate with the current WR v2 config and
the persistent-curriculum code. Verify that the game starts, both collector
files are created, and the curriculum logs show continued capture. Success for
the next two hours would be: (1) both collectors load/persist without errors;
(2) the ladder rebuilds without losing existing state on interruption; (3)
line-start episodes begin reaching at least the previous measured zone ~1,300;
(4) if this fails, the ALT lineage is judged unable to supply a deliverable
under this recipe and the frozen `save/a13_iqn_v2` result becomes the outcome.
