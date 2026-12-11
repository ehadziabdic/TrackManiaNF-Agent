"""Proposal-aligned offline training runner (JupyterLab / headless server).

Trains BC, IQL and CQL on the shipped OfflineMania datasets only. No Unity
player, no `mlagents_envs`, no local PC graphics card. This is the training
half of the proposal; true episode return and average speed are measured
later with the Unity game on a PC via `eval_policy.py`.

Per run it saves, in this order:
  1. `policy.pt`        raw policy checkpoint (torch backend)
  2. `metrics.json`     raw metrics (offline proxies + logged-data return)
  3. `losses.csv`       full loss history
  4. `loss_curve.png`   loss graph

Full proposal grid (default):
  python scripts/train_offline.py
  -> methods bc,iql,cql x datasets basic,medium,expert,mixLarge,mixSmall,
     basicSmall x seeds 0..4 x 300k updates x gamma 0.99  (= 90 runs)

Quick smoke (minutes):
  python scripts/train_offline.py --preset smoke

Gamma check (proposal): add `--gammas 0.99 0.999`.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time
import traceback
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np  # noqa: E402

import data_utils  # noqa: E402
import proposal_config as pc  # noqa: E402
import reporting  # noqa: E402
from offline_algos import BC, BCConfig, CQL, CQLConfig, IQL, IQLConfig  # noqa: E402


def get_device(requested: str = "auto"):
    import torch

    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is not available")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_torch_algo(method: str, seed: int, steps: int, gamma: float, batch_size: int, device):
    hidden = (256, 256)
    if method == "bc":
        return BC(BCConfig(hidden_sizes=hidden, batch_size=batch_size, lr=1e-3, steps=steps, seed=seed), device)
    if method == "iql":
        return IQL(
            IQLConfig(hidden_sizes=hidden, batch_size=batch_size, lr=1e-3, gamma=gamma, steps=steps, seed=seed),
            device,
        )
    if method == "cql":
        return CQL(
            CQLConfig(hidden_sizes=hidden, batch_size=batch_size, lr=1e-3, gamma=gamma, steps=steps, seed=seed),
            device,
        )
    raise ValueError(f"unknown method {method!r}")


def histories_from_result(result: dict) -> dict[str, list[float]]:
    histories: dict[str, list[float]] = {}
    for key, value in result.items():
        if key == "loss_history":
            histories["loss"] = [float(v) for v in value]
        elif key.endswith("_loss_history"):
            histories[key.removesuffix("_loss_history")] = [float(v) for v in value]
    return histories


def offline_metrics(predict_fn, transition, n_sample: int = 5000) -> dict:
    """Offline proxy metrics. These are NOT episode returns (no game here)."""
    rng = np.random.default_rng(12345)
    n = min(n_sample, transition.size)
    idx = rng.choice(transition.size, size=n, replace=False)
    obs = transition.observations[idx]
    act = transition.actions[idx]
    pred = np.asarray(predict_fn(obs), dtype=np.float64)
    pred_clipped = np.clip(pred, pc.ACTION_LOW, pc.ACTION_HIGH)
    act_clipped = np.clip(act, pc.ACTION_LOW, pc.ACTION_HIGH)
    return {
        "offline_action_mse_raw": float(np.mean((pred - act) ** 2)),
        "offline_action_mse_clipped": float(np.mean((pred_clipped - act_clipped) ** 2)),
        "pred_action_mean": [float(v) for v in pred.mean(axis=0)],
        "pred_action_std": [float(v) for v in pred.std(axis=0)],
        "pred_frac_outside_box": float(np.mean(np.abs(pred) > 1.0)),
        "offline_metrics_note": "proxy on logged data; true episode return needs Unity eval on a PC",
    }


def save_torch_policy(algo, method: str, gamma: float, path: Path) -> None:
    import torch

    policy = getattr(algo, "policy", None)
    if policy is None:
        raise RuntimeError(f"{method} has no policy module after fit")
    hidden = list(getattr(algo.config, "hidden_sizes", (256, 256)))
    path.parent.mkdir(parents=True, exist_ok=True)
    # BC policy is a plain nn.Sequential; IQL/CQL use GaussianPolicy (.net, .act_dim).
    if hasattr(policy, "net"):
        first_linear = policy.net[0]
        act_dim = int(policy.act_dim)
    else:
        first_linear = policy[0]
        act_dim = int(policy[-1].out_features)
    torch.save(
        {
            "format": "proposal_torch_v1",
            "method": method,
            "obs_dim": int(first_linear.in_features),
            "act_dim": act_dim,
            "hidden_sizes": hidden,
            "gamma": float(gamma),
            "state_dict": policy.state_dict(),
        },
        path,
    )


def _d3rlpy_config(config_cls, **desired):
    params = inspect.signature(config_cls).parameters
    kwargs = {k: v for k, v in desired.items() if k in params}
    return config_cls(**kwargs)


def train_one_d3rlpy(method: str, transition, data: dict, seed: int, steps: int, gamma: float, batch_size: int, device):
    """Optional d3rlpy backend. Only used when --backend d3rlpy is requested."""
    import d3rlpy
    from d3rlpy.dataset import MDPDataset

    mdp_kwargs = dict(
        observations=transition.observations.astype(np.float32),
        actions=transition.actions.astype(np.float32),
        rewards=transition.rewards.reshape(-1).astype(np.float32),
        terminals=transition.terminals.reshape(-1).astype(np.float32),
        timeouts=transition.timeouts.reshape(-1).astype(np.float32),
    )
    try:
        dataset = MDPDataset(next_observations=transition.next_observations.astype(np.float32), **mdp_kwargs)
    except TypeError:
        dataset = MDPDataset(**mdp_kwargs)  # ordered files only; see docs/rl_env.md

    device_arg = "cuda:0" if str(device) == "cuda" else "cpu"
    if method == "bc":
        cfg = _d3rlpy_config(d3rlpy.algos.BCConfig, batch_size=batch_size)
    elif method == "iql":
        cfg = _d3rlpy_config(d3rlpy.algos.IQLConfig, batch_size=batch_size, gamma=gamma)
    elif method == "cql":
        cfg = _d3rlpy_config(d3rlpy.algos.CQLConfig, batch_size=batch_size, gamma=gamma)
    else:
        raise ValueError(method)
    algo = cfg.create(device=device_arg)
    try:
        algo.fit(dataset, n_steps=steps)
    except TypeError:
        algo.fit(dataset, n_steps=steps, n_steps_per_epoch=max(1, steps // 10))

    def predict(observations):
        return np.asarray(algo.predict(np.asarray(observations, dtype=np.float32)), dtype=np.float64)

    return algo, predict, {"steps": steps, "backend": "d3rlpy"}


def train_one(method, dataset_name, seed, steps, gamma, backend, out_root: Path, transition, data, dataset_stats, device, batch_size):
    run_dir = out_root / "runs" / method / dataset_name / f"gamma_{pc.gamma_tag(gamma)}" / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    histories: dict[str, list[float]] = {}

    if backend == "d3rlpy":
        algo, predict_fn, summary = train_one_d3rlpy(method, transition, data, seed, steps, gamma, batch_size, device)
        policy_name = None
        save_method = getattr(algo, "save", None)
        if callable(save_method):
            try:
                save_method(str(run_dir / "policy.d3rlpy"))
                policy_name = "policy.d3rlpy"
            except Exception:
                policy_name = None
    else:
        algo = build_torch_algo(method, seed, steps, gamma, batch_size, device)
        result = algo.fit(transition, n_steps=steps)
        histories = histories_from_result(result)
        summary = {k: v for k, v in result.items() if not k.endswith("_history") and k != "loss_history"}
        predict_fn = algo.predict
        policy_path = run_dir / "policy.pt"
        save_torch_policy(algo, method, gamma, policy_path)
        policy_name = policy_path.name

    elapsed = time.time() - started
    metrics = {
        "method": method,
        "dataset": dataset_name,
        "seed": int(seed),
        "gamma": float(gamma),
        "n_updates": int(steps),
        "backend": backend,
        "device": str(device),
        "seconds": round(elapsed, 2),
        "policy_file": policy_name,
        **dataset_stats,
        **offline_metrics(predict_fn, transition),
        "fit_summary": summary,
        "paper_iql_return_ref": pc.PAPER_IQL_RETURNS.get(dataset_name),
    }
    written = reporting.save_run_outputs(
        run_dir, metrics, histories, title=f"{method} / {dataset_name} / gamma={gamma} / seed={seed}"
    )
    metrics["run_dir"] = str(run_dir)
    metrics["written"] = written
    return metrics


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=["smoke", "full"], default=None, help="smoke = tiny run for pipeline verification")
    p.add_argument("--methods", nargs="+", choices=list(pc.METHODS), default=None)
    p.add_argument("--datasets", nargs="+", choices=list(pc.DATASETS), default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--steps", type=int, default=None, help=f"gradient updates per run (proposal default {pc.UPDATES_DEFAULT})")
    p.add_argument("--gammas", nargs="+", type=float, default=None, help="e.g. 0.99 or 0.99 0.999")
    p.add_argument("--backend", choices=["torch", "d3rlpy"], default="torch")
    p.add_argument("--batch-size", type=int, default=pc.BATCH_SIZE)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--out", type=str, default="output")
    p.add_argument("--dataset-dir", type=str, default=None)
    p.add_argument("--fail-fast", action="store_true", help="stop at the first failed run instead of continuing the grid")
    return p


def resolve_args(args):
    smoke = args.preset == "smoke"
    args.methods = args.methods or (("bc",) if smoke else pc.METHODS)
    args.datasets = args.datasets or (("basicSmall",) if smoke else pc.DATASET_ORDER)
    args.seeds = args.seeds or ([0] if smoke else list(pc.SEEDS_DEFAULT))
    args.steps = args.steps or (200 if smoke else pc.UPDATES_DEFAULT)
    args.gammas = args.gammas or [pc.GAMMA_DEFAULT]
    out = Path(args.out)
    args.out_root = out if out.is_absolute() else (REPO_ROOT / out)
    args.dataset_dir = Path(args.dataset_dir) if args.dataset_dir else pc.DATASET_DIR
    return args


def main(argv=None) -> int:
    args = resolve_args(build_parser().parse_args(argv))
    device = get_device(args.device)
    print(f"device={device} backend={args.backend} steps/run={args.steps}")
    print(f"methods={list(args.methods)} datasets={list(args.datasets)} seeds={args.seeds} gammas={args.gammas}")
    total = len(args.methods) * len(args.datasets) * len(args.seeds) * len(args.gammas)
    print(f"planned runs={total}  out={args.out_root}")

    failures: list[str] = []
    done = 0
    for dataset_name in args.datasets:
        try:
            transition, data = data_utils.load_transition(dataset_name, args.dataset_dir)
            stats = data_utils.dataset_stats(data, dataset_name)
        except Exception as exc:
            failures.append(f"{dataset_name}: load failed ({exc})")
            print(f"FAILED load {dataset_name}: {exc}", flush=True)
            if args.fail_fast:
                break
            continue
        print(f"dataset {dataset_name}: n={transition.size} logged_return={stats.get('dataset_return_mean')} ({stats.get('dataset_return_kind')})", flush=True)
        for gamma in args.gammas:
            for method in args.methods:
                for seed in args.seeds:
                    done += 1
                    label = f"[{done}/{total}] {method} {dataset_name} gamma={gamma} seed={seed}"
                    print(label, flush=True)
                    try:
                        m = train_one(method, dataset_name, seed, args.steps, gamma, args.backend, args.out_root, transition, data, stats, device, args.batch_size)
                        print(f"  done in {m['seconds']}s mse_clipped={m['offline_action_mse_clipped']:.6f} -> {m['run_dir']}", flush=True)
                    except Exception as exc:
                        failures.append(f"{label}: {exc}")
                        print(f"  FAILED: {type(exc).__name__}: {exc}", flush=True)
                        traceback.print_exc()
                        if args.fail_fast:
                            break
                if args.fail_fast and failures:
                    break
            if args.fail_fast and failures:
                break
        if args.fail_fast and failures:
            break

    print(f"\nfinished runs attempted={done} failures={len(failures)}")
    for failure in failures:
        print(f"  FAILED {failure}")
    print(f"aggregate with: python scripts/aggregate_results.py --out {args.out_root}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
