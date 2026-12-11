# A13-Race-like track for OfflineMania

This document is our plan for this folder. The benchmark's own readme is in
`readme.md` (the upstream repository is cloned here unchanged).

The phased plan with tests and gates is
`../.wagent/docs/plans/offlinemania-a13-plan.md`; this file keeps the
inventory and the measured facts.

It sits next to `../Trackmania/linesight`, which is the TrackMania Nations
Forever agent (the online RL project that is now frozen and documented).

## What OfflineMania is

[OfflineMania](https://github.com/ganjiro/OfflineMania) is a published benchmark
environment for offline reinforcement learning in racing games (COG24, arXiv
2407.09415), built on the Unity 3D engine and based on the IR-Project. It simulates a
single-agent racing game and ships pre-collected datasets at different expertise levels.

| Part | What it is |
|---|---|
| Observation | 15 raycasts over a 180 degree field of view in front of the car, plus the car's XYZ velocity components (33 floats in total) |
| Action | two continuous values: the steering angle (-1 left to 1 right) and the acceleration/braking (-1 braking to 1 full throttle) |
| Reward | progress along the track, minus a collision penalty that scales with the car's speed: `r = r_prog - lambda * ||v_car||` when in contact with a wall |
| Episode | a fixed 2,000 steps with a randomized start position and orientation |
| Datasets | Basic 100k, Medium 100k, Expert 100k, Mix Large 200k (90 percent basic, 7 percent medium, 3 percent expert), Mix Small 5k, Basic Small 5k |

Two things in it are directly relevant to what we learned in the TrackMania project:

1. **The collision penalty is already velocity-scaled.** That is the form the A13 plan's
   section 2 recommended for the crash penalty ("a bigger constant would buy crashes instead
   of laps, the published mitigation scales the penalty with the kinetic energy"), and it is
   what the benchmark uses.
2. **Offline RL removes the online instability.** The A13 agent collapsed three times in a
   row while training online, every time the same way: the learner traded lateral safety
   for speed and the run went from faster to unreliable. Learning from a fixed dataset
   cannot have that failure mode, because the data does not move.

## The plan for the track

The idea is to build a track that resembles A13-Race inside this environment, so that
the same question can be asked in an offline setting: can an agent learn a fast lap on a
TrackMania-like map from logged data?

The A13-Race geometry to reproduce, measured from the map itself:

| Feature | On A13-Race | Why it matters |
|---|---|---|
| length | 2,930 m | the lap time scale |
| road width | about 36 m in the final sector (x 350 to 386) | the width the agent has to place the car in |
| the big diagonal | zones 4400 to 4900, a 46 degree corner | where the agent used to clip the outside wall |
| the ramp and the jump | zones 3200 to 4100, the landing at x 646 to 649 with the ramp edge at 639 to 641 | the single remaining failure mode of both policies: 12 of 20 rollouts died here |
| the tube | zones 4900 to 5150 | the section where braking costs the most |
| the descent | zones 5150 to 5450, the car flies 8 to 9 m above the road | the fastest section (116.9 m/s in the reference lap) |
| the boost pads | zones 5450 to 5750, pad B around zone 5616 | 110.6 m/s in the reference lap |
| the final straight | zones 5750 to 5872, the arch at x 368 | the reference crosses it at 88 m/s |

The reference numbers to compare against come from the 32.33 s reference lap of A13-Race,
which is a recorded input timeline and can be replayed frame by frame.

## 2026-11-12: independent review outcome (appended)

An independent review (4 agents: 3 research, 1 code-reviewer) plus local measurement changed the plan's assumptions. Corrected facts and artifacts:

**Paper (arXiv:2407.09415, CoG 2024, DOI 10.1109/CoG60054.2024.10645657):** IQL is the only offline algorithm that works; exact Table I cells: expert 1192±1, mixLarge 828±38, medium 789±58, basic 98±38, mixSmall 10±32, basicSmall 20±102; TD3+BC and CQL are negative on every dataset. 5 seeds, mean ± std, 300k updates, ~1 h on RTX 2070. Datasets are snapshots of the same PPO policy at 1k/5k/12.5k updates (inferred mapping, flagged by the review), 2000-step episodes, λ=50 (paper only, not in the repo). No hyperparameters are released; the training code is not released; the repo is the wrapper + datasets + player only.

**Measured on this clone (h5py, bitwise float64):**
- basic/medium/expert: terminals=0, timeouts=50 at i≡1999 (mod 2000); 99900/99900 successor pairs match exactly outside the last two transitions of each episode (i≡1998,1999); reward/step×2000 = 93.2/813.2/1191.9 (expert matches paper exactly, 1191.91±0.26; medium's data mean exceeds the paper's IQL result).
- mixLarge_1 (48) / mixLarge_2 (47) / mixSmall (1): terminals==timeouts on identical rows (2000-step ends). basicSmall: no flags. The old "never both 1" spec fails on shipped data.
- mixLarge_1/basicSmall/mixSmall/every-file actions exceed Box(-1,1) (expert accel 81.1% |a|>1; medium 36.2%; basic ~1%).
- mix files are globally shuffled (0/4000 sampled successor pairs); no segment structure exists. `get_dataset` concatenates mixLarge_1+2 at index 100000 (decorrelated join).
- mix provenance, exact-bitwise membership of sampled rows vs the shipped files: mixLarge_1 49.2% basic / 0% medium+expert; mixLarge_2 0% basic / 10.8% medium; mixSmall 44.5% basic / 1.0% medium / 0% expert; basicSmall 50.7% basic. The 90/7/3 recipe is not bitwise-verifiable against these files; do not build conclusions on it.
- Checksums and per-file stats are in `output/figures/` outputs (cell 1, 4, 8 of `notebooks/01_dataset_eda.ipynb`).

**Bugs fixed in this session (scripts):** IQL TD target used `temperature=3.0` with no discount (now `gamma=0.99`, AWR decoupled to `weight_temp=3.0`); CQL conservative penalty was detached, sign-backwards and had no logsumexp (now CQL(H): logsumexp over policy+uniform samples minus Q(data), merged with separate `sac_temperature`, γ configurable); smoke test always printed PASS (now v2 d3rlpy API, refuses shuffled files, exits 1 on DEGRADED); `eval_policy.py` (seed now seeds the action space, leak check waits up to 10s and reports dead/alive/unknown, `--leak-policy strict`, 120s default timeout, POSIX start_new_session, leak counts split out); P1 schema test corrected to the measured data (`scripts/test_dataset_schema.py` — passes all seven files).

**Corrected P1 spec:** `docs/p1-spec-corrections.md` (the `.wagent` plan file is outside this subproject's editable scope and still carries the old text; its owner must update it or authorize the edit).

**Unity spike (P4):** IR-Project ships the full Unity project (`SelfDrivingCars/`: 2 scenes, Car/Checkpoint/Starting Grid prefabs, 6 C# scripts, Kenney kit vendored as 112 CC0 FBXs, `ProjectVersion.txt` = **2021.3.6f1**, no `Packages/manifest.json` → install ML-Agents manually). The shipped OfflineMania player was built with 2021.3.6f1 + com.unity.ml-agents **2.0.1** + protocol **1.5.0** (confirmed in this clone's rewritten `TrainScene_timers.json`). Legal pair: 2021.3.6f1 + com.unity.ml-agents 2.0.1 (as-shipped) or 2.2.1-exp.1 (Release 19, preview packages). 2022 LTS is not supported for mlagents-envs 0.28. IR-Project agents observe **64 floats** (wall/checkpoint sensors + velocity, per the prefab), not OfflineMania's 33, and IR-Project has no progress reward at all (only −0.01/step plus checkpoint bonuses): the rebuild must re-implement the 33-float observation and the `r_prog − λ‖v‖` wall-contact penalty. Unity is NOT installed on this machine; the spike starts with Hub + editor (~3-4 GB) and is your go-ahead.

**Notebook:** `notebooks/01_dataset_eda.ipynb` (executed, 0 errors; figures in `output/figures/`). Game runs and training were NOT performed; see the blocked list there.

## Installation

The repository is already cloned here. The environment is built and verified working: the
Unity player launches headless and one episode plays through (a total reward of -1,185.7 with
random actions on the mixSmall dataset).

```powershell
conda create -y -n offlinemania python=3.10
C:\Users\eminha\miniconda3\envs\offlinemania\python.exe -m pip install "numpy<1.24" "protobuf<3.21" "gymnasium==0.29.1" h5py "mlagents==0.28.0"
```

Two pins are not optional, and both failed loudly before they were fixed:

- **numpy below 1.24.** The ML-Agents runtime uses the `np.bool` alias, which numpy removed
  in 1.24. Without the pin it dies in `steps_from_proto` with "module 'numpy' has no
  attribute 'bool'".
- **protobuf below 3.21.** The generated protobuf code in ML-Agents 0.28 predates the
  protobuf 4 change and raises "Descriptors cannot be created directly" on the newer
  protobuf. This one also breaks tensorboard inside the environment, which is harmless here
  because nothing in this project uses it.

Then run it:

```powershell
cd C:\Users\eminha\Documents\Projects\RL\offlinemania
C:\Users\eminha\miniconda3\envs\offlinemania\python.exe main.py `
  --game_file 'Game/Windows/OfflineMania.exe' `
  --dataset_path 'Game/OfflineMania/Datasets' `
  --dataset_name 'mixLarge'
```

On Linux the game file is `Game/Linux/OfflineMania.x86_64` and the files need
`chmod -R 755 Game/Linux/OfflineMania.x86_64`.

### Use a separate environment, not the A13 one

The repository's `requirements.txt` only pins `gymnasium==0.29.1`, but
`OfflineMania/offlineManiaWrapper.py` also imports `mlagents_envs` (the Unity ML-Agents
Toolkit), `h5py` and `numpy`. The ML-Agents package pulls its own torch build, and the
TrackMania project has a deliberately pinned stack (python 3.11, numpy 1.26.4, torch 2.1.2+cu121,
torchrl 0.2.1, tensordict 0.2.1). Installing ML-Agents into that environment would replace
torch under the A13 project, so the environment is separate.

### Where downloaded files go

| File | Folder |
|---|---|
| an OfflineMania dataset (`.h5`, same six fields as the shipped ones) | `custom_datasets/` while it is new, or `Game/OfflineMania/Datasets/` to sit next to the shipped six |
| a TrackMania map (`.Challenge.Gbx`) used as a reference | `track_references/` |
| a TrackMania replay (`.Replay.Gbx`) used as a reference | `track_references/` |
| a ghost that should become a racing line for the A13 agent | that belongs to the other project: `../Trackmania/linesight/ghosts/` |

The shipped datasets keep their names (`basic.h5`, `basicSmall.h5`, `expert.h5`,
`medium.h5`, `mixLarge_1.h5`, `mixLarge_2.h5`, `mixSmall.h5`). A custom dataset
should say what it is in the name, for example `a13like_expert_100k.h5`.

### What is already in the folder

| Path | What it is |
|---|---|
| `Game/Windows/OfflineMania.exe` | the Unity player (0.6 MB, the data sits in `OfflineMania_Data`) |
| `Game/OfflineMania/Datasets/*.h5` | the six datasets: basic 54 MB, basicSmall 2.7 MB, expert 54 MB, medium 54 MB, mixLarge_1 and _2 54 MB each, mixSmall 2.7 MB |
| `main.py` | the entry point: `gym.make('OfflineMania-v0', game_files=..., no_graphics=True, time_scale=20)`, then the dataset is loaded and one episode is played with random actions |
| `OfflineMania/offlineManiaWrapper.py` | the gymnasium wrapper: the behaviour name is `CarDriver?team=0`, the observation space is 33 floats and the action space is 2 floats |

## Open questions to settle when we pick this up

1. **Answered 2026-11-12: there is no map editor in OfflineMania, and no scene
   source either.** The repository ships the compiled player, the Python
   wrapper and the datasets, but no `.unity`, `.prefab`, `.cs` or
   `ProjectSettings`. Its upstream, [IR-Project](https://github.com/monidp9/IR-Project),
   does publish the Unity assets: two scenes, the car, checkpoint and starting
   grid prefabs, six C# scripts (including the ML-Agents `CarDriverAgent`),
   and 112 hand-placed Kenney Racing Kit FBX road/prop pieces (`roadStraight`,
   `roadRamp`, `roadCornerLarge`, `roadStraightBridge`, `roadEnd`, ...). So a
   custom track is possible, but it is a rebuild in the Unity editor from the
   IR-Project kit, not an edit of the shipped track. Unity is not installed on
   this machine; the plan's P4 gate time-boxes that spike to one day.
2. **Answered 2026-11-12: no, the environment does not use a racing line.**
   The wrapper exposes 15 raycasts and the velocity vector, and progress comes
   from the Unity side. Checkpoints are prefab triggers tracked by
   `TrackCheckpoints.cs`; a line would only exist for scripted dataset
   generation, and it would live in the Unity scene as placed transforms, not as
   a numpy file.
3. The datasets are logged by scripted policies in this benchmark. For an A13-like track we
   would want the same: a "medium" policy that completes the track and an "expert" one that
   drives the reference lap's line. The scripted drivers would be C# play-mode
   scripts in the Unity project, because the Python side only sees the built
   player.
4. Which algorithm first? The benchmark reports baselines for online RL, offline RL and a
   hybrid, so there is a reference point to compare against. The plan starts with
   behaviour cloning on `expert`, then IQL and CQL on `mixLarge`.
5. The A13 agent's telemetry is images, and this environment wants raycasts, so the logged
   data cannot be reused directly. What can be reused is the geometry, the reward design
   lessons and the measurement protocol. The reward form is already the one the
   A13 plan recommended: progress minus a velocity-scaled collision penalty.

## Proposal alignment (2026-12-06)

The short course proposal (`../docs/Project_Proposal_Short.docx`) is now the
spec for this folder. Main method IQL, baselines behaviour cloning, CQL and
random, 3 methods x 6 datasets x 5 seeds = 90 runs at 300k updates, gamma 0.99
plus a 0.999 check, primary metrics episode return and average speed. Training
runs in JupyterLab on the server from logged data only; the Unity game is used
only for testing on a PC.

Implemented in `scripts/`:

| File | Role |
|---|---|
| `proposal_config.py` | Single source of truth for the grid, datasets, seeds, gammas and paper reference returns |
| `data_utils.py` | HDF5 loading (mixLarge = two files) and logged-data return / speed statistics |
| `train_offline.py` | BC/IQL/CQL runner; saves `policy.pt`, `metrics.json`, `losses.csv`, `loss_curve.png` per run under `output/runs/` |
| `aggregate_results.py` | `aggregate_summary.csv`, `dataset_returns.csv`, PNG graphs under `output/graphs/` |
| `eval_policy.py` | PC-side Unity evaluation; now also loads trained `policy.pt` files and reports average speed |

Entry points: `notebooks/02_offline_rl_training_and_aggregation.ipynb` (run/analyse on the
server) and `docs/raw/README_JUPYTERLAB.md` (upload, install, smoke run, timing, full
grid, download, PC evaluation, troubleshooting). Note: `Game/Windows/
OfflineMania.exe` and its managed DLLs are currently missing, so game-based
evaluation cannot run until the upstream player is restored. Offline training
does not need it.

