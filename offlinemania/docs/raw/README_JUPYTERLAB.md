# OfflineMania on JupyterLab, step by step

This is the small-step guide for the short proposal. Training runs on the
university JupyterLab server (NVIDIA L40S). The Unity game is used only for
testing, on a PC. Your own PC graphics card is not used for training.

## What runs where

| Stage | Where | Needs Unity player? | Output |
|---|---|---:|---|
| Dataset check | JupyterLab server | No | pass/fail printout |
| BC / IQL / CQL training | JupyterLab server | **No** | `output/runs/.../metrics.json`, `losses.csv`, `loss_curve.png`, `policy.pt` |
| Aggregate tables and graphs | JupyterLab server | No | `output/aggregate_summary.csv`, `output/graphs/*.png` |
| True episode return + average speed | PC with Unity player | **Yes** | `output/eval/*.json` |

Proposal grid: 3 methods (BC, IQL, CQL) x 6 datasets (basic, medium, expert,
mixLarge, mixSmall, basicSmall) x 5 seeds = 90 runs, 300k updates each,
gamma 0.99 (plus one gamma 0.999 check). If a full run is too slow, the
proposal allows 3 seeds.

## Step 0 (PC): make the upload zip

The datasets must travel with the code. The Unity `Game/` folder must not.
From `C:\Users\eminha\Documents\Projects\RL` in PowerShell:

```powershell
$stage = "$env:TEMP\offlinemania_jupyterlab"
New-Item -ItemType Directory -Force $stage | Out-Null
Copy-Item notebooks\OfflineMania\Datasets $stage\OfflineMania\Datasets -Recurse
Copy-Item notebooks\scripts $stage\scripts -Recurse
Copy-Item notebooks\notebooks\02_offline_rl_training_and_aggregation.ipynb $stage\
Copy-Item notebooks\requirements.txt $stage\
Copy-Item notebooks\docs\raw\README_JUPYTERLAB.md $stage\
Compress-Archive -Path "$stage\*" -DestinationPath "$env:TEMP\offlinemania_jupyterlab.zip" -Force
```

## Step 1 (JupyterLab): upload and unzip

1. Open your JupyterLab server.
2. Upload `offlinemania_jupyterlab.zip` into your home folder.
3. Open a terminal in JupyterLab and run:

```bash
unzip -o offlinemania_jupyterlab.zip -d offlinemania
cd offlinemania
ls Game/OfflineMania/Datasets
```

You should see 7 files: `basic.h5`, `basicSmall.h5`, `expert.h5`, `medium.h5`,
`mixLarge_1.h5`, `mixLarge_2.h5`, `mixSmall.h5`.

## Step 2 (JupyterLab): check Python and GPU

```bash
python --version
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

If CUDA is already available, do not reinstall torch. If not, install the
torch build matching the server CUDA shown by `nvidia-smi`, for example:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Step 3 (JupyterLab): verify datasets

```bash
python scripts/test_dataset_schema.py --dataset-dir Game/OfflineMania/Datasets
```

Expected: `RESULT: PASS` on all seven files. Action-range warnings are data,
not failures (recorded actions exceed the declared Box(-1, 1)).

## Step 4 (JupyterLab): smoke run (about a minute)

```bash
python scripts/train_offline.py --preset smoke
ls output/runs/bc/basicSmall/gamma_0_990/seed_0
```

Expected files: `metrics.json`, `losses.csv`, `loss_curve.png`, `policy.pt`.
Open `loss_curve.png` in JupyterLab to confirm graphs save correctly.

## Step 5 (JupyterLab): time one real run, then launch the grid

Time one proposal-sized run first and extrapolate (90 runs total):

```bash
time python scripts/train_offline.py --methods iql --datasets expert --seeds 0 --steps 300000 --gammas 0.99
```

Then the full grid (run it in a terminal or `tmux`, not a notebook cell, so a
closed browser tab does not kill it):

```bash
nohup python scripts/train_offline.py --gammas 0.99 > output/logs/train_grid.log 2>&1 &
tail -f train_grid.log
```

Gamma check afterwards (proposal): repeat with `--gammas 0.999` for IQL on
one dataset (for example expert) and compare in `aggregate_results.py`.

## Step 6 (JupyterLab): aggregate tables and graphs

```bash
python scripts/aggregate_results.py --out outputs
ls output output/graphs
```

Expected: `aggregate_summary.csv`, `dataset_returns.csv`, and PNGs in
`output/graphs/` (action MSE by method/dataset, logged-data returns, gamma
comparison if both gammas were run). Every run also keeps its own
`loss_curve.png`. Raw `metrics.json` files are saved before any figure.

## Step 7: download results

In JupyterLab, zip the outputs folder and download it:

```bash
tar -czf offlinemania_output.tar.gz output
```

Keep at least: every `metrics.json`, `losses.csv`, `aggregate_summary.csv`,
`dataset_returns.csv`, all PNG graphs, and the `policy.pt` files you want to
test in the game.

## Step 8 (PC, only for true episode returns): Unity evaluation

This needs the restored Unity player (`Game/Windows/OfflineMania.exe`), which
is currently missing locally. Once restored, on the PC:

```powershell
cd C:\Users\eminha\Documents\Projects\RL\notebooks
& C:\Users\eminha\miniconda3\envs\offlinemania\python.exe scripts\eval_policy.py --policy torch --policy-file output\runs\iql\expert\gamma_0_990\seed_0\policy.pt --episodes 20 --out output\eval\iql_expert_seed0.json
& C:\Users\eminha\miniconda3\envs\offlinemania\python.exe scripts\test_eval_result.py output\eval\iql_expert_seed0.json
```

Report from the JSON: `mean` and `sd` of episode return, plus
`mean_speed_mean`. Never merge these game numbers with the offline proxy
metrics from Step 6 in the same table without labelling them.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `torch.cuda.is_available()` is False | Wrong wheel. Reinstall torch from the index matching `nvidia-smi` CUDA; do not use plain `pip install torch` blindly. |
| `ModuleNotFoundError: h5py` | `pip install -r requirements.txt`, then restart the kernel. |
| Run is too slow | Reduce seeds 5 to 3 (allowed by the proposal), then re-time. Keep steps at 300k for comparability. |
| d3rlpy backend fails | Use the default pure-PyTorch backend (`--backend torch`). It is the cross-check implementation and handles the shuffled mix datasets correctly. |
| Notebook kernel dies mid-grid | Run the grid in a terminal with `nohup` (Step 5), not in a cell. Finished runs are already saved per-run. |
| Out of memory | Lower `--batch-size` (default 256) for a rerun and note it in that run's metrics comparison. |
