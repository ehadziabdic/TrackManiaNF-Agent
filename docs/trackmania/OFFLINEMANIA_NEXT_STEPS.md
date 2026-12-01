# OfflineMania next steps: how to start this part of the project

Review date: 2026-11-29. Scope: read-only inspection of `RL/notebooks/` (renamed from `RL/offlinemania`), its docs/scripts/notebook, the frozen `RL/trackmania/linesight/` context docs, and the current filesystem state. Nothing was run, installed, started or edited except this file.

Confidence labels used below: **high** = directly observed in the filesystem or read in a file this review opened; **medium** = recorded by an earlier session in a document, not re-executed here; **low** = inference from those sources. Every "done/pending" status is derived from files, not from assumptions.

---

## 1. What OfflineMania is, and why it came after TrackMania

[OfflineMania](https://github.com/ganjiro/OfflineMania) is a published offline-RL racing benchmark (COG 2024, arXiv 2407.09415, DOI 10.1109/CoG60054.2024.10645657) built on Unity, derived from IR-Project. It ships a compiled Unity player, a Gymnasium wrapper and seven pre-collected HDF5 datasets. This clone was at upstream HEAD `6b95e0d64fcacdf6924249d68edcf34944336e85` when the EDA was written; there is no `.git` directory in `notebooks/` now, so that HEAD cannot be verified locally today. **[medium / high for current absence]** (`notebooks/notebooks/01-dataset-eda.ipynb`, cell 12; direct check of `notebooks/`)

| Part | Contract | Source |
|---|---|---|
| Observation | 15 raycasts over a 180 degree forward field of view plus XYZ velocity = **33 floats**, `Box(-inf, inf, (33,))`, float32 | `notebooks/A13_TRACK_PLAN.md:22`; `notebooks/OfflineMania/offlineManiaWrapper.py:30` |
| Action | 2 continuous values: steering (-1 left, +1 right) and acceleration/braking (-1 brake, +1 throttle); declared `Box(-1, 1, (2,))` | `A13_TRACK_PLAN.md:23`; wrapper `:29` |
| Reward | progress along the track minus a wall-contact penalty scaled by speed: `r = r_prog - lambda * ||v_car||`. The paper uses **lambda = 50**; the literal value appears nowhere in the repo code or README | `A13_TRACK_PLAN.md:24`, `:65`; EDA notebook cell 10 |
| Episode | fixed **2,000 steps**, randomized start position and orientation, `terminated` always False and `truncated` at step 2000 | `A13_TRACK_PLAN.md:25`; wrapper `:71-76`; EDA cell 10 |
| Datasets | basic 100k, medium 100k, expert 100k, mixLarge 200k (shipped as two 100k files), mixSmall 5k, basicSmall 5k; six fields each: observations, actions, rewards, next_observations, terminals, timeouts, all float64 | `A13_TRACK_PLAN.md:26`; `scripts/test_dataset_schema.py:36` |

Why it was chosen after the online TrackMania work, in the words of the project plan:

1. **The collision penalty is already velocity-scaled.** `A13_TRACK_PLAN.md:30-33` says this is exactly the form the A13 plan's section 2 recommended for the crash penalty: a bigger constant would buy crashes instead of laps, while the published mitigation scales the penalty with kinetic energy. The benchmark's `r_prog - lambda * ||v||` is that form.
2. **Offline RL removes the online instability.** `A13_TRACK_PLAN.md:34-37` records that the A13 agent collapsed three times in a row while training online, always the same way: the learner traded lateral safety for speed and went from faster to unreliable. Learning from a fixed dataset cannot have that failure mode because the data does not move.

The stated goal is to rebuild an A13-Race-like track inside OfflineMania and ask the same question offline: can an agent learn a fast lap on a TrackMania-like map from logged data (`A13_TRACK_PLAN.md:39-43`). What transfers from the frozen project is geometry, reward design lessons and measurement protocol, not telemetry: the A13 agent's observations are images, while this environment wants raycasts (`A13_TRACK_PLAN.md:175-178`). **[high]**

Benchmark reference points recorded in `A13_TRACK_PLAN.md:65` **[medium, paper not opened directly in this review]**: IQL is the only offline algorithm that works; expert 1192 +/- 1, mixLarge 828 +/- 38, medium 789 +/- 58, basic 98 +/- 38, mixSmall 10 +/- 32, basicSmall 20 +/- 102; TD3+BC and CQL are negative on every dataset; 5 seeds, 300k updates, about 1 h on an RTX 2070. No hyperparameters or training code were released; the repo is wrapper + datasets + player only.

---

## 2. Exact current folder inventory

Root: `C:\Users\eminha\Documents\Projects\RL\`. The benchmark directory is now `notebooks\`; the old `offlinemania\` path no longer exists. The root README already points to this document (`README.md:10`). **[high]**

### Present and upstream benchmark material

| Path | What it is | Status |
|---|---|---|
| `notebooks/main.py` | Upstream entry point: `gym.make('OfflineMania-v0', ...)`, `time_scale=20`, one random-action episode (`main.py:5-22`). Default `--game_file` is `Game/Windows/OfflineMania.exe`. | Present; default target is currently missing (below) |
| `notebooks/requirements.txt` | Upstream, one line: `gymnasium==0.29.1`. Incomplete as an environment spec: the wrapper also needs `mlagents_envs`, `h5py`, `numpy` (`A13_TRACK_PLAN.md:119-121`). | Present, incomplete |
| `notebooks/OfflineMania/__init__.py`, `offlineManiaWrapper.py` | Upstream registration + Gymnasium wrapper; behavior name hardcoded `CarDriver?team=0`; `get_dataset('mixLarge')` concatenates `mixLarge_1` + `mixLarge_2` at index 100000 (`:86-98`). | Present |
| `notebooks/OfflineMania/Datasets/*.h5` | Seven shipped files, exact byte sizes observed: basic/expert/medium/mixLarge_1/mixLarge_2 = 56,804,096 each; basicSmall/mixSmall = 2,844,096 each. | Present, sizes match `A13_TRACK_PLAN.md:144` |
| `notebooks/Game/Windows/OfflineMania_Data/` | Unity player data: `level0`, `resources.assets`, `sharedassets0.assets`, `globalgamemanagers`, `Managed/`, `ML-Agents/Timers/TrainScene_timers.json`, `Plugins/`, `Resources/`, `StreamingAssets/`. | Present |
| `notebooks/Game/Windows/MonoBleedingEdge/` | Unity Mono runtime config files. | Present |
| `notebooks/Game/Windows/OfflineMania.exe` | The playable binary. | **MISSING** (direct check: `Test-Path` False; no `.exe` anywhere under `Game/`). `OfflineMania_Data/Managed/` contains **28 `.pdb` files and 0 `.dll` files**. The docs say the player was launched headless and one episode played through (`A13_TRACK_PLAN.md:85-87`; EDA cell 12), and `scripts/_time_ts20.log` records a historical 2,000-step run in 9.98 s with a clean player exit. Current state cannot reproduce that; the binary and managed DLLs were lost or stripped at some point. **[high]** |
| `notebooks/readme.md` | Cited repeatedly as the upstream README (`A13_TRACK_PLAN.md:3-4`, EDA cell 10). | **MISSING**: no `readme.md`/`README.md` anywhere under `notebooks/`. **[high]** |
| `notebooks/.git` | Upstream clone metadata. | **MISSING**; the only `.git` under `RL/` is `trackmania/.git`. Cannot check out the missing binary from the clone. **[high]** |

### Present custom work (not upstream)

| Path | What it is | Status |
|---|---|---|
| `notebooks/A13_TRACK_PLAN.md` | 179-line plan, inventory, measured corrections, installation notes and open questions. | Present, current source of truth |
| `notebooks/docs/rl_env.md` | Training-env record: `offlinemania-rl` pin set and verify command. Says the smoke test trains a tiny BC and needs user approval before it is ever run (`:39`). | Present |
| `notebooks/docs/p1-spec-corrections.md` | Corrected schema spec versus the old plan assertions. | Present |
| `notebooks/docs/unity-spike-manual.md` | Manual P4 runbook: install, license, project setup, ML-Agents pairing, sensor/reward patch, build, gate, timing budget, rollback. | Present, but its pre-staged installer path is stale (below) |
| `notebooks/scripts/test_dataset_schema.py` | Executable corrected P1 spec; documented as passing all seven files. | Present; not re-run in this review |
| `notebooks/scripts/smoke_rl_env.py` | d3rlpy + pure-torch BC smoke; exits 1 when d3rlpy half is DEGRADED; refuses shuffled files. | Present; documented as never run with approval |
| `notebooks/scripts/eval_policy.py` | N-episode eval harness, one Unity process per episode, JSON result contract, leak checks, `--leak-policy strict`, 120 s timeout. `POLICY_FACTORIES` currently contains only `random` (`:74`); npz/module policies are explicitly deferred to P2 (`:81`). | Present; game-run pending |
| `notebooks/scripts/offline_algos.py` | Pure-torch BC, IQL, CQL(H); documented fidelity limits (no target networks for IQL, fixed-alpha CQL). | Present; no training done |
| `notebooks/scripts/random_baseline.py` | Thin 20-episode wrapper around `eval_policy.py`, writes `results/random_baseline.json`. | Present; not run |
| `notebooks/scripts/test_env_contract.py`, `test_eval_result.py` | Game contract test and result-JSON validator. | Present; not run |
| `notebooks/scripts/setup_rl_env.ps1` | Creates/resumes `offlinemania-rl` (Python 3.11, torch 2.6.0+cu124, d3rlpy 2.8.1). | Present; env already exists |
| `notebooks/scripts/make_eda_notebook.py` | Generates and executes the EDA notebook. | Present; notebook already executed |
| `notebooks/notebooks/01-dataset-eda.ipynb`, `notebooks/figures/fig1-action-ranges.png`, `fig2-episode-returns-vs-paper.png` | Executed EDA (13 cells, 0 errors per the docs), figures present. | Present |
| `notebooks/assets/A13.jpg`, `track.png` | Map imagery used as reference. | Present; provenance not documented **[low]** |

### Placeholders, scratch and stale references

| Path | Finding |
|---|---|
| `notebooks/custom_datasets/` | **Empty**. Intended for new datasets (e.g. `a13like_expert_100k.h5`) per `A13_TRACK_PLAN.md:126-137`. **[high]** |
| `notebooks/track_references/` | **Empty**. Intended for `.Challenge.Gbx` maps and `.Replay.Gbx` references (`A13_TRACK_PLAN.md:131-132`). The real A13 references still live in `trackmania/linesight/maps/` and `ghosts/`. **[high]** |
| `notebooks/scripts/_explore_tmp.py`, `_recon_tmp.py`, `_time_tmp.py`, `_time_ts20.log` | Pre-existing scratch files, explicitly left untouched by the earlier session for the user to delete (EDA cell 11). `_explore_tmp.py:4` and `_recon_tmp.py:5` still hardcode the **old** path `...\RL\offlinemania\OfflineMania\Datasets`, which no longer exists. **[high]** |
| `notebooks/scripts/__pycache__/`, `OfflineMania/__pycache__/` | Generated bytecode for Python 3.10 and 3.11. No action needed. **[high]** |
| Installer at `.wagent\inbox\unity\UnitySetup64-2021.3.6f1.exe` | Pre-staged in `unity-spike-manual.md:5-12` (expected 2,355,504,576 bytes). **Not present**: no `.wagent` directory exists, no Unity setup executable anywhere under `RL/`. **[high]** |
| Unity editor | Not installed: `C:\Program Files\Unity\Editor\Unity.exe` and `C:\Program Files\Unity\Hub\Editor` both absent. Consistent with `A13_TRACK_PLAN.md:79`. **[high]** |
| Both conda env prefixes | Present: `offlinemania` and `offlinemania-rl` exist under `C:\Users\eminha\miniconda3\envs\`. `linesight` also exists. **[high]** |
| Installed package versions (from `site-packages/*.dist-info`, no code executed) | `offlinemania`: gymnasium 0.29.1, mlagents 0.28.0, numpy 1.23.5, protobuf 3.20.3, h5py 3.16.0. `offlinemania-rl`: torch 2.6.0+cu124, d3rlpy 2.8.1, numpy 2.4.6, gymnasium 1.0.0, h5py 3.16.0. Matches `docs/rl_env.md:9-16, 41-49`. CUDA availability itself was **not** re-verified here. **[high for dist-info, medium for runtime behaviour]** |
| `notebooks/results/` | Does not exist yet; `eval_policy.py:406-409` creates the output directory when a baseline is first written. **[high]** |

---

## 3. The plan that exists: phases, gates, done versus pending

### The external plan file is missing

`A13_TRACK_PLAN.md:6-8` states that the phased plan with tests and gates lives at `../.wagent/docs/plans/offlinemania-a13-plan.md`, and that this file keeps only the inventory and measured facts. That file **does not exist**. Searches performed: `RL/.wagents/` (contains only empty `docs/` and `docs/specs/` directories, no files), no `RL/.wagent` (singular) directory at all, recursive filename search across `RL/` and across `C:\Users\eminha\.config\opencode\.wagents` found nothing named `offlinemania*` or `a13-plan`. **[high]**

There is also a direct contradiction in the local docs: `p1-spec-corrections.md:3` and EDA cell 11 say the plan document's P1 section, test-plan table and decision log were updated on 2026-11-12, while `A13_TRACK_PLAN.md:77`, EDA cell 2 and `make_eda_notebook.py:84` say the plan file still carries the pre-fix spec and needs its owner. Given the file is absent, none of those update claims can be verified. Treat the plan as **lost or moved**, not updated. **[high]**

The reconstruction below is therefore assembled only from `A13_TRACK_PLAN.md`, `docs/p1-spec-corrections.md`, `docs/rl_env.md`, `docs/unity-spike-manual.md`, the executed EDA notebook and the scripts. It is an inference from those files, not a quote from the missing plan. **[medium]**

| Phase | Goal and gate from available files | Status from available files |
|---|---|---|
| P1: data reality + environment contract | Correct schema spec (`p1-spec-corrections.md`), dataset EDA, env contract test, 20-episode random baseline with JSON result contract. Gates: `test_dataset_schema.py` exit 0, `test_env_contract.py` exit 0, `test_eval_result.py` exit 0 on `results/random_baseline.json`. | **Partly done.** EDA executed with 0 errors; schema test documented as passing all seven files; harness and smoke exit semantics fixed; both envs installed. **Pending:** every game-dependent gate (player missing), and the baseline has never been run (EDA cell 11). |
| P2: offline baselines | BC on `expert`, then IQL and CQL on `mixLarge` (`A13_TRACK_PLAN.md:172-174`); EDA cell 11/12 suggest a `02-offline-baselines.ipynb` with BC/IQL/CQL and inference in the notebook. Training side uses `offlinemania-rl`, never imports `mlagents_envs` (`rl_env.md:7`). Gate: training works end to end and policies are scored by episode return via `eval_policy.py`. | **Pending.** `offline_algos.py` and the d3rlpy 2.8.1 env exist; no 02 notebook, no policy loader beyond `random`, no training run, smoke fit explicitly gated on user approval (`rl_env.md:39`). |
| P3: scaling study | Compare dataset size/quality against policy return. Corrected spec requires loading each `.h5` directly with h5py, never through `get_dataset`, because the wrapper concatenates decorrelated files (`p1-spec-corrections.md:13`). | **Pending.** No dedicated P3 script or notebook found. The 90/7/3 mix recipe is unverified bitwise (`p1-spec-corrections.md:15`), so a scaling table cannot rest on it yet. |
| P4: Unity spike (A13-like track plumbing) | Manual, one-day time box. Reconstruct 33-float observations, `r_prog - lambda||v||` wall penalty, 2,000 max steps, `CarDriver?team=0`, continuous 2 actions. Gate: scene opens, car moves, one `CollectObservations` logs shape `(33,)` and one `OnActionReceived` logs the action; if any fails after the box, custom track is closed and the study ends at P3 (`unity-spike-manual.md:56-88`). | **Pending / blocked.** Runbook written, nothing executed; Unity not installed; pre-staged installer missing. |
| P5: custom A13 geometry rebuild | Rebuild the A13-Race vocabulary in the Unity scene using the measured geometry in `A13_TRACK_PLAN.md:45-56` (2,930 m, 36 m final-sector width, 46 degree diagonal at zones 4400-4900, ramp/jump 3200-4100, tube 4900-5150, descent 5150-5450, boost 5450-5750, final straight 5750-5872). | **Pending and gated on P4** (`unity-spike-manual.md:106`). No design doc beyond the geometry table. |

---

## 4. Concrete next steps, ordered by dependency

These five steps are a recommendation derived from the files above, not commands that were executed. Steps that start the game or train a model were explicitly blocked without the user's word in EDA cell 11; they are marked as needing a gate.

### Step 1: restore the missing player and verify the datasets (no game launch)

1. Confirm the gap yourself:

```powershell
Test-Path 'C:\Users\eminha\Documents\Projects\RL\notebooks\Game\Windows\OfflineMania.exe'
Get-ChildItem 'C:\Users\eminha\Documents\Projects\RL\notebooks\Game\Windows\OfflineMania_Data\Managed' -Filter '*.dll'
```

Expected today: `False` and an empty DLL listing. Without a restored `.exe` and managed `.dll` set, `main.py`, `test_env_contract.py`, `eval_policy.py`, `random_baseline.py` and `_time_tmp.py` cannot run. **[high]**

2. Restore the player from the upstream release `https://github.com/ganjiro/OfflineMania` (the clone has no `.git`, so `git checkout` is not available). Copy or re-download into `notebooks/Game/Windows/`; Linux users need `Game/Linux/OfflineMania.x86_64` plus `chmod -R 755` (`A13_TRACK_PLAN.md:114-115`). Also restore the upstream `readme.md` so the contract citations have their primary source back. This step needs a decision about how invasive to be with the upstream folder (see section 6). **[high for need, low for exact recovery method]**

3. Verify the shipped data without touching Unity:

```powershell
cd C:\Users\eminha\Documents\Projects\RL\notebooks
& C:\Users\eminha\miniconda3\envs\offlinemania\python.exe scripts\test_dataset_schema.py --dataset-dir OfflineMania\Datasets
```

Expected: `RESULT: PASS` on all seven files, with action-range `WARN` lines (the declared `Box(-1, 1)` is violated by the raw recorded actions; this is data, not a failure). **[medium: documented, not re-run here]**

4. Verify both environments with the recorded commands (no training):

```powershell
& C:\Users\eminha\miniconda3\envs\offlinemania-rl\python.exe -c "import torch, numpy, h5py, d3rlpy; print(torch.__version__, torch.cuda.is_available(), numpy.__version__, d3rlpy.__version__)"
```

Expected: torch 2.6.0+cu124, cuda `True` (driver >= 551.61), numpy 2.4.6, d3rlpy 2.8.1 (`rl_env.md:24-30`). The `offlinemania` env pins numpy<1.24 and protobuf<3.21; both pins are mandatory (`A13_TRACK_PLAN.md:94-102`). **[high for install state, medium for cuda result]**

### Step 2: environment contract and random baseline (gate: user approval to run the game)

Only after Step 1 restores the player and the user explicitly allows game runs:

```powershell
cd C:\Users\eminha\Documents\Projects\RL\notebooks
& C:\Users\eminha\miniconda3\envs\offlinemania\python.exe main.py `
  --game_file 'Game/Windows/OfflineMania.exe' `
  --dataset_path 'OfflineMania/Datasets' `
  --dataset_name 'mixLarge'
& C:\Users\eminha\miniconda3\envs\offlinemania\python.exe scripts\test_env_contract.py
& C:\Users\eminha\miniconda3\envs\offlinemania\python.exe scripts\random_baseline.py
& C:\Users\eminha\miniconda3\envs\offlinemania\python.exe scripts\test_eval_result.py results\random_baseline.json
```

`test_env_contract.py` checks the 33-float state, scalar reward, and that truncation happens exactly at step 2000. `random_baseline.py` writes `results/random_baseline.json` with N=20. Historical timing at `time_scale=20` was about 10-13 s per episode, so a 20-episode baseline is roughly 4-5 minutes plus episode overhead (`_time_ts20.log`; `eval_policy.py:45-47`). Use `--leak-policy strict` if a clean process lifecycle is part of the gate. **[medium: measured by earlier session]**

### Step 3: P2 offline baselines (gate: user approval to train)

1. Run the end-to-end smoke only with explicit approval, on an **ordered** dataset:

```powershell
& C:\Users\eminha\miniconda3\envs\offlinemania-rl\python.exe scripts\smoke_rl_env.py --dataset OfflineMania\Datasets\basic.h5 --steps 200
```

Do not pass `mixSmall`, `mixLarge_1/2` or `basicSmall`: they are shuffled and the d3rlpy half will be DEGRADED by design (`smoke_rl_env.py:157-163`, `rl_env.md:35`). **[high]**

2. Create `notebooks/notebooks/02-offline-baselines.ipynb`: BC on `expert`, IQL on `mixLarge`, CQL as a reference negative per the paper, with both a d3rlpy 2.8.1 v2-API path (`XxxConfig(...).create(device=...)`) and the pure-torch fallback in `offline_algos.py`. Keep policy outputs unbounded during training and clip to `[-1, 1]` only in `act()` at deployment (`p1-spec-corrections.md:7`; `offline_algos.py:104-113`). **[medium: inferred plan]**

3. Add a policy loader to `scripts/eval_policy.py` (`POLICY_FACTORIES` at `:74` currently has only `random`) and score policies by episode return with N >= 2. **[high for current code state, medium for the needed change]**

### Step 4: P3 scaling table (depends on Step 3 being able to score policies)

Author a small script/notebook that loads each `.h5` directly with h5py and tabulates dataset, N, data-policy return, and trained-policy return with mean/sd over N episodes. Do not use `get_dataset('mixLarge')` for schema or scaling claims: it concatenates two decorrelated 100k files (`p1-spec-corrections.md:13`). Resolve or explicitly bracket the mix composition question before drawing conclusions from the 90/7/3 recipe (`p1-spec-corrections.md:15`). **[medium]**

### Step 5: P4 Unity spike (manual, user-driven, one-day box; depends on installation decisions)

Follow `notebooks/docs/unity-spike-manual.md` section by section, with two corrections to its pre-flight:

- The pre-staged 2021.3.6f1 installer is gone; re-acquire it from `https://download.unity3d.com/download_unity/7da38d85baf6/Windows64EditorInstaller/UnitySetup64-2021.3.6f1.exe` (expected 2,355,504,576 bytes) and verify size before running. Unity ID license activation is manual and must not go through the chat or the repo (`unity-spike-manual.md:26-31`).
- The suggested project path in that manual is `...\Projects\A13Like` (a sibling of the clone). Keep custom Unity work outside `notebooks/` so the benchmark stays untouched.
- Pair Unity **2021.3.6f1** with `com.unity.ml-agents` **2.0.1** (as shipped; wire protocol 1.5.0 matches `mlagents-envs==0.28.0`). Copy both IR-Project `Assets` **and** `ProjectSettings`, or tags/layers will not match and checkpoints will be ignored (`unity-spike-manual.md:36, 43-48`).
- Patch `CarDriverAgent.cs` as specified: delete the checkpoint ray sensors and checkpointDistance observation, zero-tag 15-ray wall sensor (30 floats) + velocity (3) = 33; set `Max Step` 2000, keep Behavior Name `CarDriver`/TeamId 0, randomize spawn; replace fixed penalties with progress + `-50f * velocity.magnitude` on wall contact (`unity-spike-manual.md:60-82`).
- Gate: scene opens, car moves, `CollectObservations` logs `(33,)`, `OnActionReceived` logs the action vector. If that fails after one day, stop: custom track is closed and the study ends at P3 (`unity-spike-manual.md:88`). P5 geometry work only starts after that gate passes.

**[high for runbook content, medium for outcome]**

---

## 5. TrackMania risks that apply here

| Risk | Source in the frozen project | How it applies to OfflineMania |
|---|---|---|
| **Non-potential reward terms change the optimal policy** | `a13-project-report.md:199-212` (Phase E): a clean lap scored -15.7 while dying at zone 5453 scored -13.5 and stalling at zone 280 scored -3.5, so ending the rollout paid more than finishing; `:233-238` (potential shaping made a 15 m lateral error almost free). `A13_FULL_AUDIT_BRIEF_20261126.md:94-102, 125-128` (H2): the -0.005/frame lateral penalty is non-potential, absent from the 32.330 recipe, and strongest at low speed; H7: the "final speed reward" was actually a global per-frame speed delta, not a terminal bonus. | Keep the benchmark's `r_prog - lambda||v||` form and lambda = 50. If the Unity rebuild adds shaping, verify that failing costs more than succeeding and prefer potential-difference terms to ad-hoc per-frame penalties. A wall-hugging policy is only visible through the velocity-scaled term (`EDA cell 10`). **[high for source, medium for transfer]** |
| **Replay/coverage diversity, not one trajectory** | `a13-project-report.md:30` (curriculum starts from captured states so the value function learns the whole map). `A13_FULL_AUDIT_BRIEF_20261126.md:78-86`: 651 curriculum states, but final seeds were 0 because the health filter rejected 2-wheel rail states in zones 5400-5424 and 5808-5856; H3 at `:129-131` calls the final sector structurally under-sampled. | The shipped datasets are snapshots of one scripted PPO policy and the mix files are globally shuffled (`A13_TRACK_PLAN.md:65, 71-72`). Do not treat mixLarge as a diverse replay of independent episodes; report per-dataset results and treat the 90/7/3 recipe as unverified. If new A13-like data is collected, seed the hard sections explicitly and verify coverage before training. **[high for source, medium for transfer]** |
| **Evaluate by return and completion, not training loss** | `a13-project-report.md:50-52, 142-157`: fixed protocol of 20 greedy rollouts, mean 39.8-40.0 s, 18-20/20 finishes; the 32.33 s lap is a replayable input timeline used as the yardstick. `A13_FULL_AUDIT_BRIEF_20261126.md:66-76`: 1 of 20 crossed the arch, at 107.76 s and 0.387 m/s, i.e. a crawl counted as a "finish" until speed was inspected. | `eval_policy.py` returns, mean/sd and n_ok/n_failed; `test_eval_result.py` checks that contract. BC/IQL/CQL loss values in `offline_algos.py` are diagnostics only. Always report episode return plus completion and speed/termination details; never declare success from a falling loss. **[high]** |
| **Curriculum coverage is not route mastery** | `a13-project-report.md:311-316`: the reward pays for distance along the centerline and almost nothing for lateral error, so the learner trades the line for speed; `:174-197` (ext4 -> ext5 line fix and corridor fix). `A13_FULL_AUDIT_BRIEF_20261126.md:132-138` (H4 narrower corridor makes the policy risk-averse, H6 a different line changes the speed profile). | OfflineMania exposes no lap counter or checkpoint signal in the API, so reward is the only progress proxy (`EDA cell 10`). The 15 raycasts plus velocity must actually encode lateral placement for the velocity-scaled penalty to price it. Validate both return and placed-line behaviour after the Unity rebuild; do not assume that covering the map in data means the policy has mastered the line. **[high for source, medium for transfer]** |
| **Environment process hygiene** | `a13-project-report.md:257` (a stalled plugin produced 12 fake failures; the driver had to restart the game). | `eval_policy.py` already isolates one episode per process, records player PIDs, waits for exit and supports `--leak-policy strict`. Keep those checks when adding P2 policy loaders; a leaked or frozen Unity player is a fake result. **[medium]** |
| **Two frozen stacks must stay separate** | `a13-project-report.md:32` pins python 3.11, numpy 1.26.4, torch 2.1.2+cu121, torchrl 0.2.1 for linesight. | `A13_TRACK_PLAN.md:117-124`: installing ML-Agents into the A13 env would replace its torch. Keep `offlinemania` (game/eval) and `offlinemania-rl` (training) separate; `linesight` untouched. Do not let pip upgrade gymnasium off 1.0.0 in the training env (`rl_env.md:34`). **[high]** |

---

## 6. Decisions needed from the user

1. **Restore or freeze the upstream benchmark?** The player `.exe`, managed `.dll` files, `readme.md` and `.git` metadata are missing while all docs assume they exist. Decide whether to re-fetch the exact upstream release into `notebooks/` (recommended if game-based gates matter) or declare the benchmark data-only and stop at P3. Related: keep `notebooks/` upstreamUntouched while all custom code lives in `scripts/`, `notebooks/notebooks/` and `custom_datasets/`? **[recommendation inferred, not previously decided]**
2. **Where does the authoritative plan live?** The referenced `.wagent/docs/plans/offlinemania-a13-plan.md` is gone and the docs disagree about whether it was updated. Recreate it under `RL/.wagents/docs/plans/` (the actual directory spelling) and make `A13_TRACK_PLAN.md` point there, or replace it with this document? Decide who owns P1 spec updates so the corrected spec stops being described as "needs its owner".
3. **Permission to run the game and to train.** EDA cell 11 and `rl_env.md:39` both gate game runs and training (including the smoke fit) on explicit approval. Approve Step 2 and Step 3 separately if desired.
4. **Compute budget.** Paper reference is 300k updates x 5 seeds, about 1 h per cell on an RTX 2070 (`A13_TRACK_PLAN.md:65`); local GPU is a GTX 1660 SUPER (sm_75, doc-recorded 133 GB free at the time). Choose seed count, update budget, and whether to prefer d3rlpy over the no-target-network pure-torch reference.
5. **Unity spike: yes or no, now or later?** Requires re-downloading about 2.2 GB, a manual Unity ID license, a sibling `A13Like` project, and a one-day box. If yes, confirm the project location and that it stays outside `notebooks/`.
6. **Cleanup of residue.** Delete or keep `_explore_tmp.py`, `_recon_tmp.py`, `_time_tmp.py`, `_time_ts20.log`, and fix their stale `...\RL\offlinemania\...` hardcoded paths? Also whether to remove `__pycache__` and the empty placeholder folders (currently useful as drop targets).

---

## Sources

Primary (local files opened in this review), with the date stated in each file where available:

- `C:\Users\eminha\Documents\Projects\RL\README.md` (current tree; references this document).
- `C:\Users\eminha\Documents\Projects\RL\docs\trackmania\INDEX.md` (doc index; lists this document).
- `notebooks\A13_TRACK_PLAN.md` (plan, inventory, 2026-11-12 review appendix, installation).
- `notebooks\docs\p1-spec-corrections.md` (2026-11-12 corrected P1 spec).
- `notebooks\docs\rl_env.md` (2026-11-12 verified training-env record).
- `notebooks\docs\unity-spike-manual.md` (2026-11-12/13 manual P4 runbook).
- `notebooks\OfflineMania\offlineManiaWrapper.py`, `main.py`, `requirements.txt` (upstream contract).
- `notebooks\scripts\*.py`, `setup_rl_env.ps1`, `_time_ts20.log` (implemented gates and scratch artifacts).
- `notebooks\notebooks\01-dataset-eda.ipynb` and `scripts\make_eda_notebook.py` (executed EDA, 2026-11-12).
- `trackmania\linesight\docs\a13-project-report.md` (2026-11-12 frozen-project report).
- `trackmania\linesight\docs\A13_FULL_AUDIT_BRIEF_20261126.md` (2026-11-26 02:15 evidence brief).
- Direct filesystem checks on 2026-11-29: folder contents, file sizes, `Test-Path` results for the player/Unity installer/editor, conda env prefixes and `site-packages/*.dist-info` names.
- Secondary, cited via the primary doc only: OfflineMania paper arXiv:2407.09415 (COG 2024), github.com/ganjiro/OfflineMania and github.com/monidp9/IR-Project, all as reported in `A13_TRACK_PLAN.md`. The paper and upstream README were **not** opened in this review; their contents are `medium`-confidence as relayed.

## Open questions / not verified here

- The referenced phased plan file, its test-plan table, decision log and P1 updates could not be found or verified.
- The paper, upstream README and upstream repository state were not fetched; paper numbers are relayed from `A13_TRACK_PLAN.md`.
- No game process, training step, smoke fit, schema test or env verification command was executed; all such results are quoted from the earlier session's documents. In particular, `torch.cuda.is_available()` and the schema test's current-day pass are unverified.
- The exact cause and date of loss of the player `.exe`, managed `.dll` files, `readme.md` and `.git` metadata are unknown; what would settle it is a comparison against the upstream release or another local copy.
- The provenance of `notebooks/assets/A13.jpg` and `track.png` is undocumented.
