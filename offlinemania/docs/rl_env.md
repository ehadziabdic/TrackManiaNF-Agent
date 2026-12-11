# offlinemania-rl environment record

Created and pinned by `scripts/setup_rl_env.ps1`. Do not recreate or hand-edit; rerun the script (it resumes by default, `-Force` recreates).

## What it is for

The *training* side of the split. The `offlinemania` env (Python 3.10, numpy<1.24, protobuf<3.21, mlagents 0.28.0) runs the Unity player for evaluation. `offlinemania-rl` reads the HDF5 datasets and trains the offline algorithms. Training never imports `mlagents_envs`; evaluation never imports torch.

## Pinned stack

| Component | Pin | Why |
|---|---|---|
| Python | 3.11 | d3rlpy >= 3.9; torch 2.6 supports cp311 |
| torch | 2.6.0+cu124 | sm_75 (GTX 1660 SUPER) supported; do NOT move to cu126/cu128, archives older archs |
| numpy/h5py/pandas/matplotlib/tqdm/pyyaml/pytest | latest at install time | data + tooling |
| d3rlpy | 2.8.1 | v2 API: `XxxConfig(...).create(device=...)`; v1 kwargs (`use_gpu`, `scorers`, `logdir`) are gone |

## Install order (Windows gotcha, 2026-11-12 review)

Install torch from the cu124 index FIRST. A plain `pip install d3rlpy` on Windows
resolves PyPI torch, which is a CPU-only build there; CUDA then shows as
unavailable. The script does torch first, then the base stack, then d3rlpy.

## Verify after any install

```powershell
& C:\Users\eminha\miniconda3\envs\offlinemania-rl\python.exe -c "import torch, numpy, h5py, d3rlpy; print(torch.__version__, torch.cuda.is_available(), numpy.__version__, d3rlpy.__version__)"
```

Expected: torch 2.6.0+cu124, cuda True (driver must be >= 551.61 for CUDA 12.4), d3rlpy 2.8.1.

## Known pitfalls

* d3rlpy pins `gymnasium==1.0.0`; do not let pip upgrade it.
* d3rlpy's MDPDataset reconstructs `next_observations` from row adjacency. Only basic/medium/expert are ordered; the mix files and basicSmall are shuffled and are refused by `smoke_rl_env.py`.
* d3rlpy 2.8.1 CQL has `conservative_weight` (default 5.0) and an auto-tuned Lagrange multiplier (`alpha_learning_rate>0`); the fixed-alpha path needs `alpha_learning_rate=0` and, if you want a clean fixed penalty, also `alpha_threshold=0.0`.
* `gym 0.26.2` coexists with numpy 2.4.6 and imports fine (unmaintained-banner only); prefer gymnasium-only code paths.
* d3rlpy failure mode to watch: CQL divergence, and CUDA not detected because of the CPU-torch trap above.
* The smoke test exits 0 only if BOTH the d3rlpy path and the pure-torch path pass. `RESULT: DEGRADED` means d3rlpy is not working. **The smoke test trains a tiny BC and therefore needs your go before it is ever run.**

## Status on 2026-11-12 (verified, not just installed)

`setup_rl_env.ps1` completed on the second run (the first was interrupted by your "do not run OfflineMania / setup is allowed" message; the script resumes by design).

Verified measurements:
- `torch 2.6.0+cu124`, `torch.cuda.is_available() == True` (driver OK for CUDA 12.4), `torch.cuda.get_arch_list()` includes **sm_75** (GTX 1660 SUPER).
- `numpy 2.4.6` (unpinned base stack, latest at install time; torch supports it).
- `gymnasium==1.0.0` (d3rlpy's pin), `gym 0.26.2` present alongside and importable (prints the standard "Gym unmaintained" banner; not on the code path we use).
- `d3rlpy 2.8.1`. `MDPDataset` built from `basic.h5` (float32): signatures auto-determined (continuous action, 33-float obs), **50 episodes × 2000 transitions = 100,000**, `episode_terminations == 0` (timeouts split as non-terminal episodes). No training was run at this stage.

The script ran with the pre-edit copy (the edit landed mid-download), so the fail-loud d3rlpy verify was applied AFTER the fact in the docs below; the next run will exercise it. Known residue: `gym 0.26.2` builds from source fine on Windows; do not let anything upgrade `gymnasium` off 1.0.0.
