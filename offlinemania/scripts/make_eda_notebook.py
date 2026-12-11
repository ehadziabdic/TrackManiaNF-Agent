"""Build and execute notebooks/01_dataset_eda.ipynb (read-only EDA).

No game is launched and nothing is trained. The notebook only reads the
shipped HDF5 datasets, computes dataset-quality statistics, and draws
figures into output/figures/. Runs headless on the JupyterLab server
or a local python with numpy, h5py, pandas, matplotlib, nbformat, nbclient.
"""

from __future__ import annotations

import os
import sys

import nbformat as nbf
import nbclient

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOK = os.path.join(REPO_ROOT, "notebooks", "01_dataset_eda.ipynb")

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = []

cells.append(md(r"""# OfflineMania dataset EDA (2026-11-12)

**Scope:** read-only analysis of the shipped HDF5 datasets (`Game/OfflineMania/Datasets/`). No Unity player is launched, no policy is trained, no environment is stepped. This is the "data reality" companion to the A13 plan and to `docs/p1-spec-corrections.md`.

**Environment:** `offlinemania` conda env (Python 3.10, numpy 1.23.5, h5py). **Access note:** the shipped clone at HEAD `6b95e0d`; the clone is intentionally dirty in one file (`TrainScene_timers.json`, rewritten by game runs).

**Contents:** (1) inventory + checksums, (2) schema and flag semantics, (3) action range audit, (4) episode reconstruction on the ordered files, (5) successor contiguity, (6) mix-provenance check, (7) figures, (8) environment contract summary, (9) what this means for the study.
"""))

cells.append(code(r"""import hashlib
import os
import platform

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import h5py

REPO_ROOT = os.path.dirname(os.getcwd())  # kernel cwd is the notebook's directory (see generator)
_cands = [os.path.join(REPO_ROOT, "Game", "OfflineMania", "Datasets"), os.path.join(REPO_ROOT, "OfflineMania", "Datasets")]
DATA_DIR = next((p for p in _cands if os.path.isdir(p)), _cands[0])
FIGURES = os.path.join(REPO_ROOT, "output", "figures")
os.makedirs(FIGURES, exist_ok=True)

print("python  ", platform.python_version())
print("numpy   ", np.__version__)
print("h5py    ", h5py.__version__)
print("pandas  ", pd.__version__)
print("matplotlib", matplotlib.__version__)
print("data dir", DATA_DIR)

rows = []
for fname in sorted(os.listdir(DATA_DIR)):
    if not fname.endswith(".h5"):
        continue
    path = os.path.join(DATA_DIR, fname)
    sha = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            sha.update(chunk)
    rows.append({"file": fname, "MB": round(os.path.getsize(path) / 2**20, 1),
                 "sha256": sha.hexdigest()})
pd.DataFrame(rows)
"""))

cells.append(md(r"""## 2. Schema and flag semantics

Measured facts (2026-11-12, h5py probe):

| File | N | terminals=1 | timeouts=1 | same row? | boundary flags |
|---|---|---|---|---|---|
| basic.h5 | 100,000 | 0 | 50 | n/a | timeouts at i ≡ 1999 (mod 2000) |
| medium.h5 | 100,000 | 0 | 50 | n/a | same |
| expert.h5 | 100,000 | 0 | 50 | n/a | same |
| basicSmall.h5 | 5,000 | 0 | 0 | n/a | **none at all** |
| mixLarge_1.h5 | 100,000 | 48 | 48 | yes | 2000-step ends double-flagged |
| mixLarge_2.h5 | 100,000 | 47 | 47 | yes | same |
| mixSmall.h5 | 5,000 | 1 | 1 | yes | one double-flagged end |

Everything is stored as **float64**; rewards are `(N, 1)`; flags are binary `0.0/1.0`. The plan's old "never both 1" assertion is false for the mix files. `.wagent/docs/plans/offlinemania-a13-plan.md` still carries the pre-fix spec and needs its owner. The corrected, executable spec lives in `scripts/test_dataset_schema.py`; rationale in `docs/p1-spec-corrections.md`.
"""))

cells.append(code(r"""EXPECTED = {"observations", "actions", "rewards", "next_observations", "terminals", "timeouts"}
EPISODE_LEN = 2000
FLAG_OK = {"mixLarge_1.h5", "mixLarge_2.h5", "mixSmall.h5"}

stats = []
for fname in sorted(os.listdir(DATA_DIR)):
    if not fname.endswith(".h5"):
        continue
    path = os.path.join(DATA_DIR, fname)
    with h5py.File(path, "r") as h:
        keys = set(h.keys())
        n = h["observations"].shape[0]
        a = h["actions"][:].astype(np.float64)
        r = h["rewards"][:].reshape(-1).astype(np.float64)
        t = h["terminals"][:].reshape(-1).astype(np.float64)
        to = h["timeouts"][:].reshape(-1).astype(np.float64)
        stats.append({
            "file": fname,
            "keys_ok": keys == EXPECTED,
            "N": n,
            "reward_mean": round(r.mean(), 4),
            "reward_min": round(r.min(), 2),
            "reward_max": round(r.max(), 2),
            "term_sum": int(t.sum()),
            "to_sum": int(to.sum()),
            "both_1": int(((t > 0) & (to > 0)).sum()),
            "a0_min": round(a[:, 0].min(), 3), "a0_max": round(a[:, 0].max(), 3),
            "a1_min": round(a[:, 1].min(), 3), "a1_max": round(a[:, 1].max(), 3),
            "|a0|>1 %": round(100 * np.mean(np.abs(a[:, 0]) > 1), 2),
            "|a1|>1 %": round(100 * np.mean(np.abs(a[:, 1]) > 1), 2),
            "rows_any|a|>1 %": round(100 * np.mean(np.any(np.abs(a) > 1, axis=1)), 2),
        })
df = pd.DataFrame(stats).set_index("file")
df
"""))

cells.append(md(r"""## 3. The action space is violated by every shipped file

The wrapper declares `Box(-1, 1)` for both action dims (`offlineManiaWrapper.py:29`), but the datasets store **raw, unclamped policy outputs** (PPO Gaussians before any squash). Expert accel is |a|>1 in ~81% of rows. Implications:

1. Any behavior-cloning variant trained against these targets must keep unbounded outputs, or the imitation collapses at exactly the states where the demonstrator was bold.
2. The deployment contract is therefore: **clip to [-1, 1] inside `act()`**, never inside the model, never after return logging.
3. Any d3rlpy/CORL-style config that tanh-squashes the policy will misestimate this dataset.

Reward also confirms the paper's arithmetic: expert 0.5960/step × 2000 ≈ **1192** (paper Table I, IQL expert = 1192 ± 1), medium 0.407 × 2000 ≈ **814** (789 ± 58), basic 0.047 × 2000 ≈ **93** (98 ± 38). The environment's data-generating policies really are the 1k/5k/12.5k-update PPO snapshots described in Section III-B of the paper.
"""))

cells.append(code(r"""for fname in ["basic.h5", "medium.h5", "expert.h5"]:
    with h5py.File(os.path.join(DATA_DIR, fname), "r") as h:
        r = h["rewards"][:].reshape(-1).astype(np.float64)
        n_ep = r.shape[0] // EPISODE_LEN
        ep_returns = r[: n_ep * EPISODE_LEN].reshape(n_ep, EPISODE_LEN).sum(axis=1)
        print(f"{fname:12s} episodes={n_ep} mean_return={ep_returns.mean():.2f} "
              f"sd={ep_returns.std(ddof=1):.2f} min={ep_returns.min():.2f} max={ep_returns.max():.2f}")

print()
for fname in ["basicSmall.h5", "mixSmall.h5", "mixLarge_1.h5", "mixLarge_2.h5"]:
    with h5py.File(os.path.join(DATA_DIR, fname), "r") as h:
        n = h["observations"].shape[0]
        t = h["terminals"][:].reshape(-1)
        to = h["timeouts"][:].reshape(-1)
        flags = np.nonzero((t > 0) | (to > 0))[0]
        print(f"{fname:12s} N={n} flagged_rows={len(flags)} (shuffled: episodes not reconstructable)")
"""))

cells.append(code(r"""for fname in sorted(os.listdir(DATA_DIR)):
    if not fname.endswith(".h5"):
        continue
    with h5py.File(os.path.join(DATA_DIR, fname), "r") as h:
        obs = np.ascontiguousarray(h["observations"][:])
        nobs = np.ascontiguousarray(h["next_observations"][:])
        n = obs.shape[0]
        if fname in ("basic.h5", "medium.h5", "expert.h5"):
            idx = np.arange(n - 1)
            mask = (idx % EPISODE_LEN) < EPISODE_LEN - 2
            hits = np.all(nobs[:-1] == obs[1:], axis=1)
            print(f"{fname:12s} successor contiguity {hits[mask].sum()}/{mask.sum()} (bitwise float64)")
        else:
            rng = np.random.default_rng(12345)
            idx = rng.choice(n - 1, size=4000, replace=False)
            hits = np.all(nobs[idx] == obs[idx + 1], axis=1)
            print(f"{fname:12s} successor contiguity {hits.sum()}/4000 (sampled) - shuffled file, no segment structure")
"""))

cells.append(code(r"""SOURCES = ["basic.h5", "medium.h5", "expert.h5"]
TESTS = ["basicSmall.h5", "mixSmall.h5", "mixLarge_1.h5", "mixLarge_2.h5"]

src64, src32 = {}, {}
for fname in SOURCES:
    with h5py.File(os.path.join(DATA_DIR, fname), "r") as h:
        obs = np.ascontiguousarray(h["observations"][:])
        src64[fname] = set(obs[i].tobytes() for i in range(obs.shape[0]))
        src32[fname] = set(obs[i].astype(np.float32).tobytes() for i in range(obs.shape[0]))

results = []
for fname in TESTS:
    with h5py.File(os.path.join(DATA_DIR, fname), "r") as h:
        obs = np.ascontiguousarray(h["observations"][:])
        rng = np.random.default_rng(777)
        idx = rng.choice(obs.shape[0], size=4000, replace=False)
        sample = obs[idx]
        row64 = None  # (kept for readability; exact match handled below)
        f64 = {s: sum(r.tobytes() in src64[s] for r in sample) for s in SOURCES}
        f32 = {s: sum(r.astype(np.float32).tobytes() in src32[s] for r in sample) for s in SOURCES}
        results.append({
            "file": fname,
            **{f"f64 in {s.split('.')[0]}": f"{v} ({100*v/len(sample):.1f}%)" for s, v in f64.items()},
            **{f"f32 in {s.split('.')[0]}": f"{v} ({100*v/len(sample):.1f}%)" for s, v in f32.items()},
        })

pd.DataFrame(results).set_index("file")
"""))

cells.append(code(r"""fig, ax = plt.subplots(figsize=(9, 4.5))
files = list(df.index)
x = np.arange(len(files))
ax.bar(x - 0.2, df["|a0|>1 %"], 0.4, label="steering |a|>1")
ax.bar(x + 0.2, df["|a1|>1 %"], 0.4, label="accel |a|>1")
ax.set_xticks(x, [f.replace(".h5", "") for f in files], rotation=25, ha="right")
ax.set_ylabel("% of elements")
ax.set_title("Actions exceed the declared Box(-1, 1) in every shipped dataset")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(FIGURES, "fig1_action_ranges.png"))
plt.close(fig)

fig2, ax2 = plt.subplots(figsize=(9, 4.5))
paper_iql = {"basic.h5": 98, "medium.h5": 789, "expert.h5": 1192}
means = []
labels = []
for fname in ["basic.h5", "medium.h5", "expert.h5"]:
    with h5py.File(os.path.join(DATA_DIR, fname), "r") as h:
        r = h["rewards"][:].reshape(-1).astype(np.float64)
        n_ep = r.shape[0] // EPISODE_LEN
        ep = r[: n_ep * EPISODE_LEN].reshape(n_ep, EPISODE_LEN).sum(axis=1)
        means.append(ep.mean())
        labels.append(fname.replace(".h5", ""))
ax2.bar(labels, means, label="mean episode return (this clone, 50 episodes each)")
ax2.scatter(labels, [paper_iql[f"{l}.h5"] for l in labels], color="red", zorder=5,
            label="paper Table I, IQL (5 seeds)")
ax2.set_ylabel("mean episode return")
ax2.set_title("Data-generating policy strength matches the paper (PPO at 1k/5k/12.5k updates)")
ax2.legend()
fig2.tight_layout()
fig2.savefig(os.path.join(FIGURES, "fig2_episode_returns_vs_paper.png"))
plt.close(fig2)
print("figures written to", FIGURES)
"""))

cells.append(md(r"""Figures: `output/figures/fig1_action_ranges.png`, `output/figures/fig2_episode_returns_vs_paper.png`.
"""))

cells.append(md(r"""## 8. Environment contract (read from the shipped wrapper, no game run)

| Fact | Source |
|---|---|
| Observation: 15 raycasts over 180° + XYZ velocity = 33 floats | `readme.md`; `offlineManiaWrapper.py:30` (`spaces.Box(-inf, inf, shape=(33,))`) |
| Action: 2 continuous values, Box(-1, 1) | `offlineManiaWrapper.py:29` |
| Episode: fixed 2,000 steps, randomized spawn, ±30° orientation | paper III-A; `offlineManiaWrapper.py:71-76` |
| `terminated` is **always False**, `truncated` only at step 2000 | `offlineManiaWrapper.py:61-76` |
| Seeds are ignored by `reset(seed=...)` and the constructor seed is `int(time.time())` | `offlineManiaWrapper.py:15, 36-49` |
| `time_scale=20` used for eval (`time_scale=100` default, `main.py` uses 20) | wrapper + `main.py:6` |
| Reward: progress along centerline − λ‖v‖ on wall contact, **λ = 50** | paper Eq. 1 + III-A; λ appears nowhere in the repo code or README |
| No lap counter / checkpoint signal in the API; reward is the only progress proxy | wrapper source |
| Players were built with Unity **2021.3.6f1** + com.unity.ml-agents **2.0.1** + protocol **1.5.0** | `Game/Windows/.../TrainScene_timers.json` (rewritten by our runs) |

Consequences: (1) all evaluation must run N episodes and report mean ± sd, never a seed; (2) the score metric is the episode return; (3) any "wall-hugging" policy will be visible only through the velocity-scaled collision term.
"""))

cells.append(md(r"""## 9. What this means for the course of work

**Fixed in this session (scripts, `.py`):** IQL discount bug (`offline_algos.py`, gamma=0.99, AWR decoupled to `weight_temp`), CQL conservative penalty (now CQL(H): logsumexp over policy+uniform samples minus Q(data), no detach, separate `sac_temperature`), smoke test exit semantics (d3rlpy path must pass or the script exits 1; shuffled files refused), eval harness (seed now reaches the action space, leak check waits and reports tri-state, `--leak-policy strict`, 120 s timeout, POSIX `start_new_session`), P1 test spec corrected to the measured data (`scripts/test_dataset_schema.py` — **passes on all seven files**). Plan doc (`.wagent/docs/plans/offlinemania-a13-plan.md`) P1 section, test-plan table and decision log updated 2026-11-12 (edit rights granted for OfflineMania-related files).

**Blocked without your explicit word:** running the Unity player (20-episode random baseline, `test_env_contract.py`, any evaluation of trained policies), and running **training** (no BC/IQL/CQL updates, not even the smoke fit). The `offlinemania-rl` env install is in progress; it is infrastructure only, nothing is trained.

**Still open:** (1) mixLarge composition cannot be reproduced bitwise from the release files (~0% exact-row match vs medium/expert in the probe below); treat the paper's 90/7/3 recipe as unverified here; (2) IQL/CQL reference implementation lacks target networks (documented deviation; prefer d3rlpy); (3) Unity is not installed — the P4 spike needs Hub + 2021.3.6f1 (~3-4 GB), your go-ahead required; (4) d3rlpy + torch cu124 must be verified end-to-end once the install finishes; (5) `_explore_tmp.py` / `_recon_tmp.py` / `_time_tmp.py` / `_time_ts20.log` pre-existing scratch files are left untouched for you to delete if unwanted.

**Suggested order:** finish `offlinemania-rl` install → build P2 notebook (`notebooks/02_offline_rl_training_and_aggregation.ipynb`, inference in `.ipynb`) with BC/IQL/CQL on expert + mixLarge, all evaluation still behind your permission gate → P3 scaling table → P4 Unity spike only if you want the custom track.
"""))

cells.append(md(r"""## 10. Reproducibility

| Item | Value |
|---|---|
| Date | 2026-11-12 |
| Machine | GTX 1660 SUPER (sm_75), 133 GB free |
| OfflineMania clone HEAD | `6b95e0d64fcacdf6924249d68edcf34944336e85` ("Update readme.md") |
| Unity player build | 2021.3.6f1, com.unity.ml-agents 2.0.1, protocol 1.5.0 |
| Paper | arXiv:2407.09415, CoG 2024, DOI 10.1109/CoG60054.2024.10645657, 5 seeds per cell, 300k offline updates |
| Seeds in this notebook | EDA RNG seeds: 12345 (contiguity), 777 (provenance) |
| Checksums | see cell 1 output |
"""))

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"name": "python3", "display_name": "Python 3 (offlinemania)", "language": "python"},
    "language_info": {"name": "python", "version": "3.10"},
}
nb.cells = cells

os.makedirs(os.path.dirname(NOTEBOOK), exist_ok=True)
with open(NOTEBOOK, "w", encoding="utf-8") as fh:
    nbf.write(nb, fh)

print("written:", NOTEBOOK)

client = nbclient.NotebookClient(
    nb,
    timeout=900,
    kernel_name="python3",
    resources={"metadata": {"path": os.path.dirname(NOTEBOOK)}},
)
client.execute()
with open(NOTEBOOK, "w", encoding="utf-8") as fh:
    nbf.write(client.nb, fh)
print("executed:", NOTEBOOK)

cells_out = client.nb.cells
errors = [c for c in cells_out if c.get("outputs") and any(o.get("output_type") == "error" for o in c["outputs"])]
print("cells with errors:", len(errors))
sys.exit(1 if errors else 0)
