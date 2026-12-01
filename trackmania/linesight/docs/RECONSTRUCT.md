# Reconstructing the A13 result

The whole repository is the deliverable. There is no separate bundle: the
saved policy, the record lap, the racing line, the map, the config, the
environment and the video all live in their normal places and are tracked by
git (the `.gitignore` exceptions at the bottom of `linesight/.gitignore` keep
them in).

## What is where

| What | Path |
|---|---|
| the saved policy, 18:20 checkpoint | `save/a13_iqn_v2/weights1.torch` (also `weights2.torch`, `optimizer1.torch`, `scaler.torch`, `accumulated_stats.joblib`) |
| the exact inputs of the 32.330 s lap | `save/a13_iqn_v2/best_runs/A13_32_330/A13_32_330.inputs` |
| the config at the moment of the record | `save/a13_iqn_v2/best_runs/A13_32_330/config.bak.py` |
| the racing line the policy was trained on | `maps/A13-Race_0.5m_cl_ext5.npy` |
| the map itself, official A13-Race | `maps/A13-Race.Challenge.Gbx` (no ghost inside) |
| the video of the record lap | `logs/video/a13_record_32_330.mp4` |
| the report | `docs/a13-project-report.md` |
| the telemetry figure | `docs/figures/a13-telemetry-comparison.png` |
| the exact Python environment | `docs/environment.txt` |
| SHA-256 of the files above | `docs/CHECKSUMS.sha256` |

## 1. Verify the files

From `Trackmania/linesight`:

```powershell
$bad = 0
Get-Content docs\CHECKSUMS.sha256 | ForEach-Object {
    $hash, $path = $_ -split '  ', 2
    $actual = (Get-FileHash $path -Algorithm SHA256).Hash.ToLower()
    if ($actual -ne $hash) { Write-Output "MISMATCH $path"; $bad++ }
}
if ($bad -eq 0) { Write-Output "all hashes match" } else { Write-Output "$bad mismatches" }
```

## 2. Check the checkpoint loads, without the game

```powershell
C:\Users\eminha\miniconda3\envs\linesight\python.exe -c "import torch; sd=torch.load(r'save\a13_iqn_v2\weights1.torch', map_location='cpu', weights_only=False); print(len(sd), 'tensors,', sum(v.numel() for v in sd.values()), 'parameters')"
```

Expected: `22 tensors, 3559837 parameters`.

The environment of the run is in `docs/environment.txt` (Python 3.11.18,
torch 2.1.2+cu121, CUDA 12.1, GTX 1660 SUPER). `requirements_pip.txt` and
`requirements_conda.txt` are the project's own dependency lists.

## 3. Replay the 32.330 s lap in the game

Prerequisites:

- TrackMania Nations Forever running windowed, on the A13-Race map;
- the TMInterface plugin listening on port 8480;
- ffmpeg on `PATH` for the recording (`record_demo.py` captures the desktop).

```powershell
C:\Users\eminha\miniconda3\envs\linesight\python.exe -u scripts\record_demo.py `
  --replay save\a13_iqn_v2\best_runs\A13_32_330\A13_32_330.inputs `
  --out logs\video\replay_32_330.mp4 --port 8480 --seconds 75
```

Expected: the plugin drives the recorded inputs; the in-game lap time is
32.330 s; the recording shows the car completing the lap.

## 4. Re-measure the saved policy

20 greedy rollouts, all started from the line:

```powershell
C:\Users\eminha\miniconda3\envs\linesight\python.exe -u scripts\telemetry_driver.py `
  --rollouts 20 --port 8480 --out logs\telemetry\deliverable_check.jsonl `
  --line-starts-only --checkpoint a13_iqn_v2
```

Expected, as measured on 2026-11-11 and 2026-11-12: 18 to 20 of 20 rollouts
finish, mean lap 39.9 s, best 36.45 s. The full ladder is in the report:
world record 26.40 s, author 31.70 s, gold 33.79 s, the reference lap the line
was built from 32.33 s.

## What is not in the repository

- The replay buffer (about 9.6 GB at 500,000 memories). The training run is
  therefore not bit-reproducible.
- The training snapshots outside `save/a13_iqn_v2`. They are local evidence,
  not part of the result.
- The game itself and the TMInterface plugin, which are third-party software.

What is reproducible exactly: the saved policy, its evaluation, and the record
lap from its recorded inputs.

## Provenance

- The weights are the 18:20 checkpoint of the v2 lineage. A byte-identical
  backup is kept locally at `save/a13_iqn_v2_backup_20261111_1820_final`.
- `best_runs/A13_32_330/config.bak.py` is the config at the moment the record
  lap was written. Its 17 architecture keys were compared with the live
  `config_files/config.py` on 2026-11-12 and all 17 are identical, so the
  weights load under the current code.
- `maps/A13-Race_0.5m_cl_ext5.npy` is the line the policy was trained on.
  `maps/A13-Race.Challenge.Gbx` is the official map, copied from the game's
  `Tracks\Challenges` folder; it contains no ghost.
