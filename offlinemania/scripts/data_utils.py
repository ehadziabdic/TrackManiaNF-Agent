"""Dataset loading and logged-data statistics for OfflineMania.

Training on the JupyterLab server uses only the shipped HDF5 files. This
module never imports the Unity wrapper (`mlagents_envs`), so it runs headless
on a Linux GPU server exactly as it does locally.

Logged-data return (`dataset_return`) is the "return of the data itself"
baseline from the proposal. For the ordered files (basic/medium/expert) it is
computed exactly by segmenting at timeout flags. The mix files and
basicSmall are globally shuffled, so exact episode returns cannot be
reconstructed; for those we report `mean(reward) * 2000` and label it an
estimate (`dataset_return_kind == "estimated"`).
"""

from __future__ import annotations

import statistics
from pathlib import Path

import numpy as np

import proposal_config as pc


def load_h5_file(path: Path) -> dict[str, np.ndarray]:
    import h5py  # lazy: only needed when actually reading dataset files

    with h5py.File(path, "r") as handle:
        return {key: np.array(handle[key]) for key in handle.keys()}


def load_logical_arrays(name: str, dataset_dir: Path | None = None) -> dict[str, np.ndarray]:
    """Load one logical dataset (mixLarge concatenates its two files)."""
    parts = [load_h5_file(p) for p in pc.dataset_files(name, dataset_dir)]
    if len(parts) == 1:
        return parts[0]
    keys = parts[0].keys()
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}


def load_transition(name: str, dataset_dir: Path | None = None):
    """Load a logical dataset as an offline_algos.Transition."""
    from offline_algos import Transition

    data = load_logical_arrays(name, dataset_dir)
    transition = Transition(
        observations=data["observations"],
        actions=data["actions"],
        rewards=data["rewards"],
        next_observations=data["next_observations"],
        terminals=data["terminals"],
        timeouts=data["timeouts"],
    )
    return transition, data


def segment_episode_returns(rewards: np.ndarray, timeouts: np.ndarray, terminals: np.ndarray) -> list[float]:
    """Exact segmented episode returns for ordered files."""
    rewards = np.asarray(rewards, dtype=np.float64).reshape(-1)
    ends = (np.asarray(timeouts).reshape(-1) > 0) | (np.asarray(terminals).reshape(-1) > 0)
    returns: list[float] = []
    total = 0.0
    for reward, is_end in zip(rewards, ends):
        total += float(reward)
        if is_end:
            returns.append(total)
            total = 0.0
    return returns


def average_speeds(observations: np.ndarray) -> np.ndarray:
    """Per-step speed from the velocity tail of the 33-float observation.

    Layout (see A13_TRACK_PLAN.md): 15 raycasts (30 floats) + XYZ velocity (3).
    Speed is the norm of the last three components.
    """
    obs = np.asarray(observations, dtype=np.float64)
    if obs.ndim != 2 or obs.shape[1] < 3:
        raise ValueError(f"expected (N, >=3) observations, got {obs.shape}")
    return np.linalg.norm(obs[:, -3:], axis=1)


def dataset_stats(data: dict[str, np.ndarray], logical_name: str) -> dict:
    """Logged-data statistics saved with every run (the data-return baseline)."""
    rewards = np.asarray(data["rewards"], dtype=np.float64).reshape(-1)
    timeouts = data["timeouts"]
    terminals = data["terminals"]
    ordered = logical_name in pc.ORDERED_DATASETS

    stats: dict = {
        "dataset": logical_name,
        "n_transitions": int(len(rewards)),
        "ordered": bool(ordered),
        "reward_mean_per_step": float(rewards.mean()) if len(rewards) else None,
        "avg_speed_logged": float(average_speeds(data["observations"]).mean()) if len(rewards) else None,
    }

    if ordered:
        episode_returns = segment_episode_returns(rewards, timeouts, terminals)
        if len(episode_returns) >= 2:
            stats["dataset_return_kind"] = "exact"
            stats["dataset_return_mean"] = float(statistics.fmean(episode_returns))
            stats["dataset_return_sd"] = float(statistics.stdev(episode_returns))
            stats["dataset_return_n_episodes"] = int(len(episode_returns))
        else:
            stats["dataset_return_kind"] = "estimated"
            stats["dataset_return_mean"] = float(rewards.mean() * pc.EPISODE_LEN)
            stats["dataset_return_sd"] = None
            stats["dataset_return_n_episodes"] = int(len(episode_returns))
    else:
        stats["dataset_return_kind"] = "estimated"
        stats["dataset_return_mean"] = float(rewards.mean() * pc.EPISODE_LEN)
        stats["dataset_return_sd"] = None
        stats["dataset_return_n_episodes"] = None

    actions = np.asarray(data["actions"], dtype=np.float64)
    if len(actions):
        stats["action_abs_mean"] = float(np.abs(actions).mean())
        stats["action_frac_outside_box"] = float(np.mean(np.abs(actions) > 1.0))
    return stats
