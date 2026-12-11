"""
End-to-end smoke test for the `offlinemania-rl` training environment.

Runs entirely offline: no Unity, no `mlagents_envs`, no long training.
It proves the full path works:

    HDF5 (Game/OfflineMania/Datasets/<name>.h5)
      -> h5py -> numpy arrays
      -> (a) d3rlpy: an MDPDataset reconstructed from the raw arrays, plus a
             few-step BC fit through the v2 API (`BCConfig(...).create(device=...)`,
             `algo.fit(dataset, n_steps=...)`)
      -> (b) the self-contained pure-torch implementation in `offline_algos.py`,
             which is always checked regardless of d3rlpy's availability

Honesty contract (2026-11-12 review):
  * This script exits 0 only if BOTH paths ran and passed.
  * If d3rlpy is unavailable, or the chosen dataset is not contiguous (see
    below), the d3rlpy half is reported as DEGRADED, not PASS, and the exit
    code is 1. "RESULT: PASS" is never printed on a degraded run.
  * d3rlpy's MDPDataset reconstructs next_observations from row adjacency
    (`episode.observations[index+1]`). That is correct only for ordered
    datasets (basic/medium/expert, ~99900/99999 adjacent pairs). The mix
    files and basicSmall are globally shuffled, so they are refused here;
    pick an ordered file for the d3rlpy smoke.

Usage:
    python scripts/smoke_rl_env.py [--dataset Game/OfflineMania/Datasets/basic.h5] [--steps 200]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Optional

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

DEFAULT_DATASET = os.path.join(
    os.path.dirname(SCRIPT_DIR), "Game", "OfflineMania", "Datasets", "basic.h5"
)


def banner(text: str) -> None:
    print("\n" + "=" * 72)
    print(text)
    print("=" * 72)


# --------------------------------------------------------------------------- #
# 1. torch / device
# --------------------------------------------------------------------------- #
def check_torch():
    banner("1. torch / device")
    import torch

    print(f"torch version      : {torch.__version__}")
    print(f"torch build (cuda) : {torch.version.cuda}")
    print(f"numpy version      : {np.__version__}")
    print(f"cuda available     : {torch.cuda.is_available()}")

    device = torch.device("cpu")
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        print(f"gpu name           : {name} (sm_{cap[0]}{cap[1]})")
        try:
            free, total = torch.cuda.mem_get_info(0)
            print(f"gpu mem free/total : {free / 2**20:.0f} MiB / {total / 2**20:.0f} MiB")
        except Exception as exc:  # pragma: no cover - driver dependent
            print(f"gpu mem free/total : unavailable ({exc})")

        try:
            dev = torch.device("cuda")
            a = torch.randn(4, 4, device=dev)
            b = torch.randn(4, 4, device=dev)
            out = (a @ b).cpu().numpy()
            print(f"gpu 4x4 matmul     : OK, shape={out.shape}, "
                  f"finite={np.isfinite(out).all()}")
            del a, b, out
            torch.cuda.empty_cache()
            device = dev
        except Exception as exc:
            print(f"gpu 4x4 matmul     : FAILED -> {type(exc).__name__}: {exc}")
            device = torch.device("cpu")
    else:
        print("gpu                : not used (CPU device selected)")

    print(f"selected device    : {device}")
    return device


# --------------------------------------------------------------------------- #
# 2. HDF5 -> numpy
# --------------------------------------------------------------------------- #
def load_hdf5(path: str):
    banner(f"2. HDF5 -> numpy  ({path})")
    import h5py

    if not os.path.exists(path):
        raise FileNotFoundError(path)

    with h5py.File(path, "r") as handle:
        keys = list(handle.keys())
        data = {k: np.array(handle[k]) for k in keys}

    for k in sorted(data):
        arr = data[k]
        print(f"  {k:20s} shape={str(arr.shape):14s} dtype={arr.dtype}")
    print(f"  transitions        : {data['observations'].shape[0]}")
    return data


def contiguity_ratio(data, sample: int = 4000) -> float:
    """Fraction of sampled adjacent pairs where next_observations[i] == observations[i+1]."""
    n = data["observations"].shape[0]
    rng = np.random.default_rng(12345)
    idx = rng.choice(n - 1, size=min(sample, n - 1), replace=False)
    a = np.ascontiguousarray(data["next_observations"][idx])
    b = np.ascontiguousarray(data["observations"][idx + 1])
    return float(np.mean(np.all(a == b, axis=1)))


def build_transition(data):
    """Flatten the raw HDF5 arrays into the Transition container."""
    from offline_algos import Transition

    return Transition(
        observations=data["observations"],
        actions=data["actions"],
        rewards=data["rewards"],
        next_observations=data["next_observations"],
        terminals=data["terminals"],
        timeouts=data["timeouts"],
    )


# --------------------------------------------------------------------------- #
# 3. d3rlpy MDPDataset + tiny fit via the v2 API
# --------------------------------------------------------------------------- #
def try_d3rlpy(data, device) -> Optional[object]:
    banner("3. d3rlpy MDPDataset (v2 API)")
    try:
        import d3rlpy
        from d3rlpy.dataset import MDPDataset
    except Exception as exc:
        print(f"d3rlpy import failed: {type(exc).__name__}: {exc}")
        return None

    print(f"d3rlpy version     : {getattr(d3rlpy, '__version__', 'unknown')}")

    ratio = contiguity_ratio(data)
    print(f"contiguity ratio   : {ratio:.4f} (fraction of adjacent rows that are true successors)")
    if ratio < 0.9:
        print("REFUSING to build an MDPDataset on this file: d3rlpy reconstructs")
        print("next_observations from row adjacency, and this dataset is shuffled.")
        print("Use basic.h5 / medium.h5 / expert.h5 for the d3rlpy smoke.")
        return None

    kwargs = dict(
        observations=data["observations"].astype(np.float32),
        actions=data["actions"].astype(np.float32),
        rewards=data["rewards"].astype(np.float32).reshape(-1),
        terminals=data["terminals"].astype(np.float32).reshape(-1),
        timeouts=data["timeouts"].astype(np.float32).reshape(-1),
    )

    try:
        dataset = MDPDataset(**kwargs)
    except Exception as exc:
        print(f"MDPDataset build failed: {type(exc).__name__}: {exc}")
        return None

    print(f"dataset size       : {len(dataset)} transitions")
    return dataset


def tiny_fit_d3rlpy(dataset, steps: int, device) -> Optional[dict]:
    banner(f"4a. d3rlpy tiny BC fit ({steps} steps)")
    import d3rlpy

    try:
        device_arg = "cuda:0" if device.type == "cuda" else "cpu"
        algo = d3rlpy.algos.BCConfig(batch_size=64).create(device=device_arg)
    except Exception as exc:
        print(f"BCConfig create failed: {type(exc).__name__}: {exc}")
        return None

    try:
        from d3rlpy.logging import NoopAdapterFactory
        fit_kwargs = dict(logger_adapter=NoopAdapterFactory(), show_progress=False)
    except Exception:
        import tempfile
        from d3rlpy.logging import FileAdapterFactory
        fit_kwargs = dict(logger_adapter=FileAdapterFactory(root_dir=tempfile.mkdtemp(prefix="om_d3rlpy_logs_")),
                          show_progress=False)
    fit_kwargs["n_steps_per_epoch"] = max(1, steps // 2)

    start = time.time()
    try:
        algo.fit(dataset, n_steps=steps, **fit_kwargs)
    except TypeError as exc:
        # older/newer fitters may not accept some kwargs; retry minimal
        print(f"fit with {list(fit_kwargs)} failed ({exc}); retrying with n_steps only")
        fit_kwargs = {"n_steps_per_epoch": max(1, steps // 2)}
        algo.fit(dataset, n_steps=steps, **fit_kwargs)
    elapsed = time.time() - start
    print(f"tiny fit completed : {elapsed:.1f} s")
    return {"algo": "d3rlpy BC", "steps": steps, "seconds": round(elapsed, 2)}


def _cuda_ok() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def tiny_fit_torch(data, steps: int) -> dict:
    banner(f"4b. self-contained pure-torch BC fit ({steps} steps)")
    import torch  # noqa: F401  (used below; was missing, caused NameError)

    from offline_algos import BC, BCConfig, Transition

    device = torch.device("cuda") if _cuda_ok() else torch.device("cpu")
    transition = build_transition(data)
    algo = BC(BCConfig(steps=steps, batch_size=64, hidden_sizes=(64, 64)), device=device)
    start = time.time()
    stats = algo.fit(transition, n_steps=steps)
    elapsed = time.time() - start
    print(f"bc stats           : {stats}")
    print(f"tiny fit completed : {elapsed:.1f} s on {device}")

    pred = algo.predict(data["observations"][:16])
    print(f"policy output      : shape={pred.shape} finite={np.isfinite(pred).all()}")
    return {"algo": "pure-torch BC", "steps": steps, "seconds": round(elapsed, 2), **stats}


# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()

    started = time.time()
    device = check_torch()
    data = load_hdf5(args.dataset)

    d3rlpy_ok = False
    dataset = try_d3rlpy(data, device)
    if dataset is not None:
        try:
            res = tiny_fit_d3rlpy(dataset, args.steps, device)
            if res:
                print(f"d3rlpy path        : OK ({res})")
                d3rlpy_ok = True
            else:
                print("d3rlpy path        : DEGRADED (tiny fit returned nothing)")
        except Exception as exc:
            import traceback

            print(f"d3rlpy path        : DEGRADED ({type(exc).__name__}: {exc})")
            traceback.print_exc()
    else:
        print("d3rlpy path        : DEGRADED (see above)")

    torch_res = tiny_fit_torch(data, args.steps)

    banner("SUMMARY")
    print(f"  d3rlpy path      : {'PASS' if d3rlpy_ok else 'DEGRADED'}")
    print(f"  pure-torch path  : PASS ({torch_res})")
    print(f"  total wall clock : {time.time() - started:.1f} s")
    if d3rlpy_ok:
        print("  RESULT           : PASS")
        return 0
    print("  RESULT           : DEGRADED (d3rlpy path did not run: exiting 1)")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
