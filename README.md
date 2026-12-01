<div align="center">

![RL_banner](media/trackmania.png)

# TrackManiaNF A13 Race Agent

**Two racing-agent projects: a frozen TrackMania IQN agent and an OfflineMania study that comes next.**

Python • PyTorch • Gymnasium • Unity • Reinforcement Learning

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1.2-red?logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29-green?logo=gym&logoColor=white)
![Status](https://img.shields.io/badge/Status-Trackmania%20frozen-6c757d)

</div>

---

## 🔍 Overview

This repository holds two related lines of work.

The first is a TrackMania Nations Forever agent that learned to drive the A13-Race map from images with an IQN agent. It is finished and frozen. Its best lap is **32.330 s**, set by the v2 agent. The human personal-best ghost is **31.430 s** and the world-record ghost is **26.400 s**. No agent lap beat the personal best. Every later lineage (v4, v5, v6, WR v1, WR v2) was slower or failed to finish from the line, so the project was closed rather than trained further.

The second is OfflineMania, a published offline-RL racing benchmark with pre-collected datasets. It was chosen because its collision penalty is already velocity-scaled, which is the form the TrackMania work converged on, and because offline learning cannot reproduce the online collapse that hurt the A13 agent. That part is at the setup stage. The shipped Unity player and some upstream files are currently missing, so the first work there is restoration and verification, not training.

Everything learned from the frozen project is written up in [`docs/trackmania/`](docs/trackmania/). The working source is kept intact in [`trackmania/linesight/`](trackmania/linesight/).

## 📋 Table of Contents

- [Overview](#-overview)
- [Repository layout](#-repository-layout)
- [Kept agents](#-kept-agents)
- [Results](#-results)
- [Frozen invariants](#-frozen-invariants)
- [Documentation](#-documentation)
- [Media](#-media)
- [What is next](#-what-is-next)
- [Author](#-author)

---

## 📁 Repository layout

```
RL/
├── docs/trackmania/     journey, technical report, OfflineMania plan
├── media/               screenshots and video placeholders for the docs
├── notebooks/           OfflineMania benchmark (renamed from offlinemania)
├── tests/               reserved for future tests (currently empty)
├── trackmania/
│   ├── agents/          replication bundle for each kept agent
│   │   ├── v2_32_330/   uniform-line agent, 32.330 s
│   │   └── v5_34_240/   PB-ghost-line agent, 34.240 s
│   └── linesight/       complete frozen project, nothing removed
├── README.md
└── .gitignore
```

## 🏁 Kept agents

Both agents are kept as the main results. They are different lines, not duplicates.

| Agent | Best lap | Reference line | What makes it distinct |
|---|---:|---|---|
| [`v2_32_330`](trackmania/agents/v2_32_330/) | **32.330 s** | `A13-Race_0.5m_cl_ext3.npy` | Follows the **uniform line** and holds the agent record. |
| [`v5_34_240`](trackmania/agents/v5_34_240/) | 34.240 s | `A13-Race_0.5m_cl_v5.npy` | Trained on **Emin's 31.430 s PB ghost line**. Slower, but the only lineage grounded in the user's own driving. |

Each folder contains the exact config, weights, optimizer, scaler, reference line, recorded lap inputs and `REPLICATE.md`. See the v2 [replication guide](trackmania/agents/v2_32_330/REPLICATE.md) and the v5 [replication guide](trackmania/agents/v5_34_240/REPLICATE.md).

## 📊 Results

| Reference | Time | Note |
|---|---:|---|
| World-record ghost | 26.400 s | Human WR, never reached by an agent |
| Emin's PB ghost | 31.430 s | Target, never beaten by an agent |
| **v2 agent** | **32.330 s** | Best agent lap, from the start line |
| v5 agent | 34.240 s | Best line-start lap on the PB ghost line |
| v4 agent | 40.950 s | Earlier normal-route lineage |
| WR v2 agent | 46.170 s | All finishes came from seeded states, none from the line |

A v5 resume produced a 33.920 s lap, but it started from a curriculum state, not the line, so it is not counted as a line-start record. Full numbers and caveats are in the [technical report](docs/trackmania/REPORT.md) and the [project journey](docs/trackmania/JOURNEY.md).

## 🔒 Frozen invariants

The three deliverable configs in `trackmania/linesight/config_files/` (`config.py`, `config_copy.py`, `config_v5_finetune.py`) are byte-identical at SHA-256 `05E4C65B8FAA360EA816465D4F0F095423C843ED339FDFFDB77FD89FFCB5C0CB`. All experiments used separate `config_v5_*.py` files and never edited these. Keep it that way if the frozen project is ever inspected.

## 📚 Documentation

| Document | Purpose |
|---|---|
| [INDEX](docs/trackmania/INDEX.md) | Entry point for the documentation set |
| [JOURNEY](docs/trackmania/JOURNEY.md) | Full version-by-version story with every number |
| [REPORT](docs/trackmania/REPORT.md) | Short technical report and results tables |
| [OFFLINEMANIA_NEXT_STEPS](docs/trackmania/OFFLINEMANIA_NEXT_STEPS.md) | Review of the benchmark and dependency-ordered next steps |

## 🖼️ Media

The documentation uses `[PLACEHOLDER: ...]` markers for media that has not been captured yet. The exact shot list and how to produce each item is in [`media/README.md`](media/README.md). The banner above is also a placeholder: replace the token in line 3 with `media/a13_banner.png` after capturing it.

## 🚀 What is next

Work moves to OfflineMania in [`notebooks/`](notebooks/). The first steps are restoring the missing Unity player and upstream README, verifying the seven HDF5 datasets, then the offline baselines. Read [`OFFLINEMANIA_NEXT_STEPS.md`](docs/trackmania/OFFLINEMANIA_NEXT_STEPS.md) before starting. Game runs and training were explicitly gated on approval in the earlier notes.

## 👤 Author

**Emin Hadziabdic** - TrackMania agent, frozen project and OfflineMania study.

---

*TrackMania work frozen 2026-11-27. No agent beat the 31.430 s personal best.*
