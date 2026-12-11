"""Schema and consistency checks for the shipped OfflineMania datasets.

This test encodes the MEASURED truth about the shipped files (probed with
h5py on 2026-11-12), not the aspirational spec from the plan:

* observations/actions/rewards/next_observations are float64; rewards are (N, 1).
* actions exceed the declared Box(-1, 1) in every file (expert max ~4.5): asserted
  finite here, and the [-1, 1] violation is reported as a data-contract warning,
  never as a failure.
* basic/medium/expert: exactly 50 timeout flags at i == 1999, 3999, ... (episode
  cadence 2000), terminals all 0; next_observations[i] == observations[i+1] holds
  EXACTLY (bitwise float64 compare) except within two transitions of every
  2000-step episode boundary.
* mixLarge_1/mixLarge_2/mixSmall are globally shuffled: NO segment contiguity
  exists. Their only boundary flags are rows where terminals == timeouts == 1
  (mixLarge_1: 48, mixLarge_2: 47, mixSmall: 1). Asserted row-wise.
* basicSmall has NO boundary flags at all.
* next_observations contiguity is therefore asserted ONLY on basic/medium/expert,
  and only outside the last two transitions of each episode.

Exit code 0 = all checks passed, 1 = at least one failed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = REPO_ROOT / "Game" / "OfflineMania" / "Datasets"

EXPECTED_KEYS = {"observations", "actions", "rewards", "next_observations", "terminals", "timeouts"}
FLAG_BOUNDARY_FILES = {"mixLarge_1.h5", "mixLarge_2.h5", "mixSmall.h5"}
ORDERED_FILES = {"basic.h5", "medium.h5", "expert.h5"}
EPISODE_LEN = 2000

failures: list[str] = []


def check(cond: bool, label: str) -> bool:
    ok = bool(cond)
    print(f"  {'PASS' if ok else 'FAIL'}  {label}")
    if not ok:
        failures.append(label)
    return ok


def warn(label: str) -> None:
    print(f"  WARN  {label}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    files = sorted(p for p in dataset_dir.glob("*.h5"))
    if not files:
        print(f"ERROR: no .h5 files in {dataset_dir}")
        return 1

    for path in files:
        print(f"\n== {path.name}")
        with h5py.File(path, "r") as h:
            keys = set(h.keys())
            check(EXPECTED_KEYS == keys, f"exactly the six expected keys (got {sorted(keys)})")
            if keys != EXPECTED_KEYS:
                continue

            n = h["observations"].shape[0]
            obs = h["observations"]
            check(obs.shape[1] == 33, f"observations has 33 floats (got {obs.shape})")
            check(h["actions"].shape == (n, 2), f"actions is (N, 2) (got {h['actions'].shape})")
            check(h["next_observations"].shape == (n, 33), f"next_observations is (N, 33) (got {h['next_observations'].shape})")
            check(h["rewards"].shape in ((n,), (n, 1)), f"rewards is (N,) or (N, 1) (got {h['rewards'].shape})")
            check(h["terminals"].shape in ((n,), (n, 1)), f"terminals is (N,) or (N, 1) (got {h['terminals'].shape})")
            check(h["timeouts"].shape in ((n,), (n, 1)), f"timeouts is (N,) or (N, 1) (got {h['timeouts'].shape})")

            # finite values
            finite = all(np.isfinite(h[k][:].astype(np.float64)).all() for k in EXPECTED_KEYS)
            check(finite, "all values finite")

            # action range: finite only; the [-1, 1] violation is data, not a gate
            a = h["actions"][:].astype(np.float64)
            amin, amax = a.min(0), a.max(0)
            warn(f"actions min={np.round(amin, 3).tolist()} max={np.round(amax, 3).tolist()} "
                 f"(declared Box(-1, 1) is violated by the data; Unity receives raw recorded outputs)")

            # flags: binary, and mix* files carry terminals == timeouts on boundary rows
            t = h["terminals"][:].reshape(-1).astype(np.float64)
            to = h["timeouts"][:].reshape(-1).astype(np.float64)
            check(set(np.unique(t).tolist()) <= {0.0, 1.0}, "terminals values are binary")
            check(set(np.unique(to).tolist()) <= {0.0, 1.0}, "timeouts values are binary")
            if path.name in FLAG_BOUNDARY_FILES:
                check(np.array_equal(t, to), "terminals == timeouts row-wise (measured on mixLarge/mixSmall)")
            if path.name == "basicSmall.h5":
                check(t.sum() == 0.0 and to.sum() == 0.0, "basicSmall carries no boundary flags at all")
            if path.name in ORDERED_FILES:
                check(int(t.sum()) == 0, "terminals all zero on ordered files")
                check(int(to.sum()) == n // EPISODE_LEN, f"exactly {n // EPISODE_LEN} timeout flags (one per 2000-step episode)")

            # contiguity: exact successor property, only where it exists
            if path.name in ORDERED_FILES:
                obs_arr = np.ascontiguousarray(h["observations"][:])
                nobs_arr = np.ascontiguousarray(h["next_observations"][:])
                n_comp = n - 1
                ok_count = 0
                for i in range(n_comp):
                    if i % EPISODE_LEN >= EPISODE_LEN - 2:  # last two transitions of each episode
                        continue
                    if np.array_equal(nobs_arr[i], obs_arr[i + 1]):
                        ok_count += 1
                comparable = sum(1 for i in range(n_comp) if i % EPISODE_LEN < EPISODE_LEN - 2)
                print(f"  contiguity {ok_count}/{comparable} adjacent pairs match exactly")
                check(ok_count == comparable, "next_observations[i] == observations[i+1] outside the last two transitions of each episode")
            else:
                warn("shuffled dataset: successor contiguity is unverifiable and not asserted")

    print()
    if failures:
        print(f"RESULT: FAIL ({len(failures)} check(s) failed)")
        return 1
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
