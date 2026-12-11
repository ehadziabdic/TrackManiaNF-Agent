"""Validate an evaluation result JSON produced by eval_policy.py.

Checks the plan's result contract: N (>= 2), n_ok, per-episode returns, mean and
sample standard deviation, and that mean/sd are consistent with the stored returns.

Usage:
    python scripts/test_eval_result.py output/eval/random_baseline.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys

REQUIRED_KEYS = {
    "schema_version", "policy", "N", "timestamp",
    "mean", "sd", "returns", "n_ok", "n_failed",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_json", help="path to the JSON written by eval_policy.py")
    args = parser.parse_args()

    with open(args.result_json, "r", encoding="utf-8") as fh:
        result = json.load(fh)

    failures: list[str] = []

    def check(cond: bool, label: str) -> bool:
        ok = bool(cond)
        print(f"  {'PASS' if ok else 'FAIL'}  {label}")
        if not ok:
            failures.append(label)
        return ok

    missing = REQUIRED_KEYS - set(result)
    check(not missing, f"missing keys: {sorted(missing) if missing else 'none'}")

    n = int(result.get("N", 0))
    check(n >= 2, f"N >= 2 (got {n})")

    returns = [float(x) for x in result.get("returns", [])]
    check(len(returns) == int(result.get("n_ok", -1)) + int(result.get("n_ok_with_leak", 0)),
          f"returns has one entry per successful episode (got {len(returns)})")

    if returns:
        mean = statistics.fmean(returns)
        sd = statistics.stdev(returns) if len(returns) > 1 else 0.0
        check(math.isclose(mean, float(result["mean"]), rel_tol=1e-9, abs_tol=1e-9),
              f"mean matches the stored returns ({mean:.6f} vs {result['mean']})")
        check(math.isclose(sd, float(result["sd"]), rel_tol=1e-9, abs_tol=1e-9),
              f"sd matches the stored returns (sample stdev {sd:.6f} vs {result['sd']})")
        check(all(math.isfinite(x) for x in returns), "all returns finite")

    # Proposal metric: average speed. Optional for old result files, checked
    # for consistency whenever the new eval harness wrote it.
    speeds = [float(ep["mean_speed"]) for ep in result.get("episodes", []) if ep.get("mean_speed") is not None]
    if speeds:
        check(result.get("mean_speed_mean") is not None, "mean_speed_mean present when episode speeds exist")
        if result.get("mean_speed_mean") is not None:
            speed_mean = statistics.fmean(speeds)
            check(math.isclose(speed_mean, float(result["mean_speed_mean"]), rel_tol=1e-9, abs_tol=1e-9),
                  f"mean_speed_mean matches stored episode speeds ({speed_mean:.6f} vs {result['mean_speed_mean']})")
        check(all(math.isfinite(x) for x in speeds), "all mean speeds finite")

    if failures:
        print(f"\nRESULT: FAIL ({len(failures)} check(s) failed)")
        return 1
    print(f"\nRESULT: PASS (policy={result.get('policy')} N={n} mean={result.get('mean'):.4f} sd={result.get('sd'):.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
