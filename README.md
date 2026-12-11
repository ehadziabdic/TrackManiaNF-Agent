<div align="center">

<img src="media/trackmania.png" alt="TrackmaniA13" width="70%">

# TrackmaniA13-Race Agent

**Two racing-agent projects: a frozen TrackMania IQN agent and an OfflineMania offline-RL study.**

Python • PyTorch • Gymnasium • Unity • Reinforcement Learning

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1.2-red?logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29-green?logo=gym&logoColor=white)
![Status](https://img.shields.io/badge/Status-TrackMania%20frozen-6c757d)

</div>

---

## 🔍 Overview

This repository holds two related lines of work.

The first is a TrackMania Nations Forever agent that learned to drive the A13-Race map from images with an IQN agent. It is finished and frozen. Its best lap is **32.330 s**, set by the v2 agent. The human personal-best ghost is **31.430 s** and the world-record ghost is **26.400 s**. No agent lap beat the personal best. Every later lineage (v4, v5, v6, WR v1, WR v2) was slower or failed to finish from the line, so the project was closed rather than trained further.

The second is OfflineMania, a published offline-RL racing benchmark with pre-collected datasets. Training runs headless on the university JupyterLab server from logged data only (BC, IQL, CQL). True episode return and average speed are measured later with the Unity game on a PC. All OfflineMania outputs, logs and figures go to `offlinemania/output/` (singular).

Full TrackMania history is in [`trackmania/docs/`](trackmania/docs/). The frozen working source is kept intact in [`trackmania/linesight/`](trackmania/linesight/). The active OfflineMania code is in [`offlinemania/`](offlinemania/).

## 📋 Table of Contents

- [Overview](#-overview)
- [Repository layout](#-repository-layout)
- [Kept models](#-kept-models)
- [Results](#-results)
- [Frozen invariants](#-frozen-invariants)
- [Documentation](#-documentation)
- [Media](#-media)
- [OfflineMania next steps](#-offlinemania-next-steps)
- [Author](#-author)

---

## 📁 Repository layout

```
RL/
├── docs/                  proposals and course templates (docs/raw/ is local-only)
├── media/                 screenshots/video for reports (banner image lives here)
├── offlinemania/          OfflineMania study (active work)
│   ├── Game/
│   │   ├── OfflineMania/  upstream Python package + Datasets/*.h5 (7 files)
│   │   └── Windows/       Unity player folder (PC-side eval only)
│   ├── scripts/           training, aggregation, eval and tests
│   ├── notebooks/         01_dataset_eda.ipynb, 02_offline_rl_training_and_aggregation.ipynb
│   ├── output/            ALL run outputs/logs/figures (singular, gitignored runs)
│   ├── custom_datasets/   drop custom .h5 datasets here
│   ├── models/            trained checkpoints (gitignored)
│   ├── docs/              spec corrections, env notes, raw planning docs
│   ├── main.py            upstream Unity smoke entry point (PC only)
│   └── requirements.txt   single requirements file (server training set)
├── trackmania/
│   ├── docs/              INDEX, JOURNEY, REPORT, OFFLINEMANIA_NEXT_STEPS
│   ├── models/            replication bundles for the two kept agents
│   │   ├── v2_32_330/     uniform-line agent, 32.330 s
│   │   └── v5_34_240/     PB-ghost-line agent, 34.240 s
│   └── linesight/         complete frozen TrackMania project, nothing removed
├── README.md
└── .gitignore             global ignores (see also offlinemania/.gitignore, trackmania/.gitignore)
```

There are three main `.gitignore` files: the global one at the repo root, `offlinemania/.gitignore` for the OfflineMania folder, and `trackmania/.gitignore` for the TrackMania wrapper. The frozen `trackmania/linesight/.gitignore` stays as the project’s own detailed ignore file.

## 🏁 Kept models

Both TrackMania agents are kept as main results. They are different lines, not duplicates.

| Model | Best lap | Reference line | What makes it distinct |
|---|---:|---|---|
| [`v2_32_330`](trackmania/models/v2_32_330/) | **32.330 s** | `A13-Race_0.5m_cl_ext3.npy` | Follows the **uniform line** and holds the agent record. |
| [`v5_34_240`](trackmania/models/v5_34_240/) | 34.240 s | `A13-Race_0.5m_cl_v5.npy` | Trained on **Emin's 31.430 s PB ghost line**. Slower, but the only lineage grounded in the user's own driving. |

Each folder contains the exact config, weights, optimizer, scaler, reference line, recorded lap inputs and `REPLICATE.md`. See the v2 [replication guide](trackmania/models/v2_32_330/REPLICATE.md) and the v5 [replication guide](trackmania/models/v5_34_240/REPLICATE.md).

## 📊 Results

| Reference | Time | Note |
|---|---:|---|
| World-record ghost | 26.400 s | Human WR, never reached by an agent |
| Emin's PB ghost | 31.430 s | Target, never beaten by an agent |
| **v2 agent** | **32.330 s** | Best agent lap, from the start line |
| v5 agent | 34.240 s | Best line-start lap on the PB ghost line |
| v4 agent | 40.950 s | Earlier normal-route lineage |
| WR v2 agent | 46.170 s | All finishes came from seeded states, none from the line |

A v5 resume produced a 33.920 s lap, but it started from a curriculum state, not the line, so it is not counted as a line-start record. Full numbers and caveats are in the [technical report](trackmania/docs/REPORT.md) and the [project journey](trackmania/docs/JOURNEY.md).

## 🔒 Frozen invariants

The three deliverable configs in `trackmania/linesight/config_files/` (`config.py`, `config_copy.py`, `config_v5_finetune.py`) are byte-identical at SHA-256 `05E4C65B8FAA360EA816465D4F0F095423C843ED339FDFFDB77FD89FFCB5C0CB`. All experiments used separate `config_v5_*.py` files and never edited these. Keep it that way if the frozen project is ever inspected.

## 📚 Documentation

| Document | Purpose |
|---|---|
| [INDEX](trackmania/docs/INDEX.md) | Entry point for the TrackMania documentation set |
| [JOURNEY](trackmania/docs/JOURNEY.md) | Full version-by-version story with every number |
| [REPORT](trackmania/docs/REPORT.md) | Short technical report and results tables |
| [OFFLINEMANIA_NEXT_STEPS](trackmania/docs/OFFLINEMANIA_NEXT_STEPS.md) | Historical review of the benchmark and next steps |
| [OfflineMania README](offlinemania/README.md) | How to run OfflineMania training and eval in the new layout |
| [JupyterLab guide](offlinemania/docs/raw/README_JUPYTERLAB.md) | Upload, smoke run, timing, full grid, download, PC eval |

## 🖼️ Media

Report media lives in [`media/`](media/). Add screenshots/video with the exact names requested in the TrackMania docs, then link them from the report. The banner at the top of this file is a placeholder until a TrackMania banner image is placed in `media/`.

## 🚀 OfflineMania next steps

Work is in [`offlinemania/`](offlinemania/). Training (BC/IQL/CQL on logged data) runs headless on the JupyterLab server and writes everything to `offlinemania/output/`. Unity evaluation (true return + speed) runs later on a PC with a restored player. See [`offlinemania/README.md`](offlinemania/README.md) for exact commands.

## 👤 Author

**Emin Hadziabdic** - TrackMania agent, frozen project and OfflineMania study.

---

*TrackMania work frozen 2026-11-27. No agent beat the 31.430 s personal best.*
