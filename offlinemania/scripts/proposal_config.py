"""Proposal-aligned configuration for the OfflineMania study.

This module is the single source of truth for the short proposal grid:

* methods: IQL (main), behaviour cloning (BC), CQL -- plus a random-policy
  baseline that only needs the Unity game (see ``eval_policy.py``);
* datasets: the six shipped driving datasets (seven files, because
  ``mixLarge`` is split into ``mixLarge_1.h5`` + ``mixLarge_2.h5``);
* budget: 300k updates per run, 5 seeds -> 3 x 6 x 5 = 90 runs;
* discount: gamma = 0.99 by default, gamma = 0.999 as the explicit check;
* metrics: episode return (mean and spread) and average speed are measured
  with the Unity game on a PC. On the JupyterLab server (no game) the runner
  saves offline proxy metrics and the logged-data return, clearly labelled.

Nothing here imports torch or h5py, so it is importable anywhere.
"""

from __future__ import annotations

from pathlib import Path

# Benchmark root = parent of scripts/ (the offlinemania/ folder).
# Datasets live in Game/OfflineMania/Datasets (the upstream Python package
# was moved under Game/). All run outputs/logs/figures go to output/ (singular).
REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = REPO_ROOT / "Game" / "OfflineMania" / "Datasets"
OUTPUT_DIR = REPO_ROOT / "output"

METHODS = ("bc", "iql", "cql")

# Logical dataset name -> shipped files, in load order.
DATASETS = {
    "basic": ("basic.h5",),
    "medium": ("medium.h5",),
    "expert": ("expert.h5",),
    "mixLarge": ("mixLarge_1.h5", "mixLarge_2.h5"),
    "mixSmall": ("mixSmall.h5",),
    "basicSmall": ("basicSmall.h5",),
}
DATASET_ORDER = tuple(DATASETS.keys())

# Ordered files keep episode structure (next_observations[i] == observations[i+1]
# outside episode boundaries). The mix files and basicSmall are shuffled.
ORDERED_DATASETS = {"basic", "medium", "expert"}

SEEDS_DEFAULT = (0, 1, 2, 3, 4)
UPDATES_DEFAULT = 300_000
BATCH_SIZE = 256
GAMMA_DEFAULT = 0.99
GAMMA_CHECK = 0.999
EPISODE_LEN = 2000
EVAL_EPISODES = 20  # proposal protocol, used by the PC-side Unity evaluation

# Paper Table I IQL returns (Macaluso et al., arXiv:2407.09415), kept only as a
# sanity reference. Verify against the logged-data returns computed at runtime;
# do not use as a success claim.
PAPER_IQL_RETURNS = {
    "expert": 1192.0,
    "mixLarge": 828.0,
    "medium": 789.0,
    "basic": 98.0,
    "mixSmall": 10.0,
    "basicSmall": 20.0,
}

OBS_DIM = 33
ACT_DIM = 2
ACTION_LOW, ACTION_HIGH = -1.0, 1.0


def dataset_files(name: str, dataset_dir: Path | None = None) -> list[Path]:
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; expected one of {sorted(DATASETS)}")
    base = Path(dataset_dir) if dataset_dir is not None else DATASET_DIR
    return [base / fname for fname in DATASETS[name]]


def gamma_tag(gamma: float) -> str:
    return f"{gamma:.3f}".replace(".", "_")
