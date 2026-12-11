# OfflineMania

Offline reinforcement learning for racing in the OfflineMania benchmark (COG 2024, arXiv:2407.09415). This folder is the active study. The frozen TrackMania project lives one level up in `../trackmania/` and is not modified by this work.

## Layout

```
offlinemania/
├── Game/
│   ├── OfflineMania/      upstream Python package (gym wrapper) + Datasets/*.h5 (7 files)
│   └── Windows/           Unity player folder (PC-side evaluation only)
├── scripts/               all runnable code (training, aggregation, eval, tests)
├── notebooks/             01_dataset_eda.ipynb, 02_offline_rl_training_and_aggregation.ipynb
├── output/                ALL outputs: runs/, logs/, graphs/, figures/, eval/ (singular)
├── custom_datasets/       drop custom .h5 datasets here
├── models/                trained checkpoints go here via output runs (gitignored)
├── docs/                  spec corrections and env notes (docs/raw/ holds planning history)
├── assets/                reference images (A13.jpg, track.png)
├── main.py                upstream Unity smoke entry point (PC only, needs the player exe)
└── requirements.txt       single requirements file (server training set at the top)
```

Important paths changed in this layout: datasets moved to `Game/OfflineMania/Datasets/`, and every run output, log and figure goes to `output/` (singular) at the project root. There is no `outputs/` folder.

## What runs where

| Stage | Where | Needs Unity player? | Output |
|---|---|---:|---|
| Dataset check | PC or JupyterLab server | No | pass/fail printout |
| BC / IQL / CQL training | JupyterLab server (L40S) | **No** | `output/runs/.../metrics.json`, `losses.csv`, `loss_curve.png`, `policy.pt` |
| Aggregate tables and graphs | JupyterLab server | No | `output/aggregate_summary.csv`, `output/dataset_returns.csv`, `output/graphs/*.png` |
| True episode return + average speed | PC with Unity player | **Yes** | `output/eval/*.json` |

Proposal grid: 3 methods (BC, IQL, CQL) x 6 datasets (basic, medium, expert, mixLarge, mixSmall, basicSmall) x 5 seeds = 90 runs, 300k updates each, gamma 0.99 (plus one gamma 0.999 check on IQL). If a full run is too slow, the proposal allows 3 seeds.

## Quick start (JupyterLab server)

```bash
cd ~/offlinemania_jupyter
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python3 scripts/test_dataset_schema.py
python3 scripts/train_offline.py --preset smoke --out output
ls output/runs/bc/basicSmall/gamma_0_990/seed_0
python3 scripts/aggregate_results.py --out output
```

Full grid (run in a terminal with `nohup`, not in a notebook cell):

```bash
mkdir -p output/logs
nohup python3 scripts/train_offline.py --gammas 0.99 --out output > output/logs/train_grid.log 2>&1 &
tail -f output/logs/train_grid.log
```

Open `notebooks/02_offline_rl_training_and_aggregation.ipynb` in JupyterLab for the guided version. The first notebook, `01_dataset_eda.ipynb`, only reads the datasets and writes figures to `output/figures/`.

Full step-by-step guide: [`docs/raw/README_JUPYTERLAB.md`](docs/raw/README_JUPYTERLAB.md).

## Code map

| File | Role |
|---|---|
| `scripts/proposal_config.py` | Single source of truth: methods, datasets, seeds, gammas, `Game/OfflineMania/Datasets` dir, `output/` dir |
| `scripts/data_utils.py` | HDF5 loading (mixLarge = two files) and logged-data return / speed statistics |
| `scripts/offline_algos.py` | Pure-PyTorch BC, IQL, CQL implementations (no d3rlpy required) |
| `scripts/train_offline.py` | Training runner; saves `policy.pt`, `metrics.json`, `losses.csv`, `loss_curve.png` per run |
| `scripts/aggregate_results.py` | `aggregate_summary.csv`, `dataset_returns.csv`, PNG graphs under `output/graphs/` |
| `scripts/eval_policy.py` | PC-side Unity evaluation; loads trained `policy.pt`, clips actions to [-1, 1], reports return + average speed |
| `scripts/random_baseline.py` | PC-side 20-episode random baseline (needs the Unity player) |
| `scripts/test_dataset_schema.py` | Dataset contract check (default dir is `Game/OfflineMania/Datasets`) |
| `scripts/test_proposal_pipeline.py` | Synthetic end-to-end pipeline test (no HDF5, no Unity) |
| `scripts/test_eval_result.py` | Validates Unity eval JSON (return mean/sd + speed) |
| `scripts/test_env_contract.py` | Unity wrapper contract check (PC only) |
| `scripts/smoke_rl_env.py` | Optional d3rlpy + pure-torch smoke; exits 1 DEGRADED without d3rlpy by design |
| `scripts/make_eda_notebook.py` | Regenerates `notebooks/01_dataset_eda.ipynb` (needs nbformat/nbclient/pandas) |
| `main.py` | Upstream Unity smoke entry point (`Game/` on sys.path, dataset default `Game/OfflineMania/Datasets`) |

## Notes

- Recorded actions exceed the declared `Box(-1, 1)` in every dataset file. Training targets stay raw/unbounded; clipping to [-1, 1] happens only at deployment in `act()`.
- `basic`/`medium`/`expert` are ordered (exact episode returns). `mixLarge`, `mixSmall` and `basicSmall` are shuffled, so logged returns there are labelled `estimated`.
- Offline proxy metrics (action MSE on logged data) are never merged with Unity game returns in the same table.
- `Game/Windows/OfflineMania.exe` is currently missing locally, so Unity evaluation cannot run until the player is restored. Offline training does not need it.
- Scratch files `scripts/_explore_tmp.py`, `_recon_tmp.py`, `_time_tmp.py` were fixed to the new dataset path but remain scratch helpers, not entry points.
