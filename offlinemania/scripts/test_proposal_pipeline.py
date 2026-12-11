"""Synthetic verification of the proposal pipeline (no HDF5, no Unity).

Run: python scripts/test_proposal_pipeline.py
Uses tiny random transitions with the linesight torch/matplotlib stack.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import data_utils  # noqa: E402
import proposal_config as pc  # noqa: E402
import train_offline  # noqa: E402
from offline_algos import Transition  # noqa: E402

FAILURES = []


def check(cond, label):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}")
    if not cond:
        FAILURES.append(label)


def synthetic_transition(n=256, seed=0):
    rng = np.random.default_rng(seed)
    obs = rng.normal(size=(n, 33)).astype(np.float32)
    obs[:, 30:33] = rng.normal(scale=5.0, size=(n, 3))  # velocity tail
    act = rng.uniform(-1, 1, size=(n, 2)).astype(np.float32)
    rew = rng.normal(size=(n, 1)).astype(np.float64)
    nxt = rng.normal(size=(n, 33)).astype(np.float32)
    term = np.zeros((n, 1), dtype=np.float64)
    tout = np.zeros((n, 1), dtype=np.float64)
    tout[n // 2 - 1, 0] = 1.0  # two synthetic episodes, so exact stats are defined
    tout[-1, 0] = 1.0
    return Transition(obs, act, rew, nxt, term, tout), {
        "observations": obs,
        "actions": act,
        "rewards": rew,
        "next_observations": nxt,
        "terminals": term,
        "timeouts": tout,
    }


def main() -> int:
    print("== proposal grid")
    check(len(pc.METHODS) * len(pc.DATASETS) * len(pc.SEEDS_DEFAULT) == 90, "3 methods x 6 datasets x 5 seeds = 90")
    check(pc.DATASETS["mixLarge"] == ("mixLarge_1.h5", "mixLarge_2.h5"), "mixLarge maps to its two files")
    check(pc.gamma_tag(0.99) == "0_990" and pc.gamma_tag(0.999) == "0_999", "gamma tags")

    print("== dataset stats (synthetic)")
    transition, data = synthetic_transition()
    stats = data_utils.dataset_stats(data, "basic")
    check(stats["dataset_return_kind"] == "exact", "ordered synthetic stats are exact")
    check(stats["dataset_return_n_episodes"] == 2, "two flagged synthetic episodes")
    check(stats["avg_speed_logged"] is not None and stats["avg_speed_logged"] > 0, "average speed computed")
    shuffled_stats = data_utils.dataset_stats(data, "mixSmall")
    check(shuffled_stats["dataset_return_kind"] == "estimated", "shuffled stats are labelled estimated")

    print("== one tiny torch training run (BC, synthetic)")
    with tempfile.TemporaryDirectory() as tmp:
        out_root = Path(tmp) / "outputs"
        metrics = train_offline.train_one(
            "bc", "basic", 0, 10, 0.99, "torch", out_root, transition, data, stats, torch.device("cpu"), 32
        )
        run_dir = out_root / "runs" / "bc" / "basic" / "gamma_0_990" / "seed_0"
        for fname in ("metrics.json", "losses.csv", "loss_curve.png", "policy.pt"):
            check((run_dir / fname).exists(), f"saved {fname}")
        saved = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        check(saved["n_updates"] == 10 and saved["method"] == "bc", "metrics.json content")
        check(abs(metrics["offline_action_mse_clipped"] - saved["offline_action_mse_clipped"]) < 1e-12, "metrics returned match file")

        print("== eval_policy loads the saved policy")
        import eval_policy

        policy = eval_policy.TorchPolicy(policy_file=str(run_dir / "policy.pt"))
        policy.reset(None)
        action = policy.act(None, transition.observations[0])
        check(action.shape == (2,) and np.all(np.abs(action) <= 1.0), "TorchPolicy action clipped to [-1, 1]")

        print("== aggregate step")
        r = subprocess.run(
            [sys.executable, str(SCRIPT_DIR / "aggregate_results.py"), "--out", str(out_root)],
            capture_output=True, text=True,
        )
        check(r.returncode == 0, "aggregate_results exit 0")
        check((out_root / "aggregate_summary.csv").exists(), "aggregate_summary.csv exists")
        check((out_root / "dataset_returns.csv").exists(), "dataset_returns.csv exists")
        check((out_root / "graphs" / "action_mse_by_method_dataset.png").exists(), "aggregate action-MSE graph exists")
        check((out_root / "graphs" / "dataset_logged_returns.png").exists(), "aggregate returns graph exists")

    print()
    if FAILURES:
        print(f"RESULT: FAIL ({len(FAILURES)} check(s) failed)")
        return 1
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
