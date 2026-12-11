# v2 best agent - replication bundle

This folder is the frozen, self-contained record of the best agent ever produced
in the Trackmania A13 project: **32.330 s**, a from-the-line lap that beat the
author's reference and remains the agent record. No later lineage (v4, v5, v6,
WR v1, WR v2) beat it. See `../../../docs/trackmania/` for the full project history.

## Files

| File | Purpose |
|---|---|
| `config.py` | Exact recipe that produced the 32.330 s run (byte copy of `best_run/config.bak.py`). `run_name="a13_iqn_v2"`, `n_steps=3`, `batch_size=512`, `takeoff_shaping_enabled=True`, `launch_assist_max_actions=40`, no-vcp cutoff 2000 ms, reference line `A13-Race_0.5m_cl_ext3.npy`. |
| `weights1.torch`, `weights2.torch` | Online/target IQN networks at the best checkpoint. `weights1` SHA-256 `C28CB2CC...69F8` (full manifest in `SHA256SUMS.txt`). |
| `optimizer1.torch`, `scaler.torch` | RAdam optimizer and GradScaler state at the same checkpoint. |
| `best_run/A13_32_330.inputs` | The recorded input sequence of the 32.330 s lap (timed key presses), for replay/inspection. |
| `best_run/q_values.joblib` | Q-value estimates saved alongside that lap. |
| `best_run/config.bak.py` | Original config backup from the run directory (identical to `config.py`). |
| `map/A13-Race_0.5m_cl_ext3.npy` | Reference centerline used by v2 (ext3 line). |
| `map/A13-Race.Challenge.Gbx` | Game map file. |
| `config_v2_eval.py`, `config_v2_continue.py` | Later v2-family configs kept for reference only; **not** the 32.330 s recipe. |

## Verify integrity

```powershell
Get-Content SHA256SUMS.txt | ForEach-Object {
  $h,$p = $_ -split '\s+',2
  $actual = (Get-FileHash $p -Algorithm SHA256).Hash.ToLower()
  "$($p): $($actual -eq $h)"
}
```

## Replicate

1. Copy `config.py` into `trackmania/linesight/config_files/config_v2_replication.py`.
2. Copy the five checkpoint files (`weights1/2`, `optimizer1`, `scaler`, and the
   matching `accumulated_stats.joblib` from `linesight/save/a13_iqn_v2`) into
   `trackmania/linesight/save/a13_iqn_v2_replication/`.
3. From `trackmania/linesight`, launch:
   `powershell -File scripts/start_real_run.ps1 -Config config_v2_replication`.
4. For a clean lap without training, use the telemetry driver with the recorded
   inputs in `best_run/A13_32_330.inputs` against `map/A13-Race.Challenge.Gbx`.

Note: the preserved checkpoint originally carries `accumulated_stats.joblib`
only in the live v2 save folder; it is deliberately not duplicated here to avoid
drift. Copy it from `linesight/save/a13_iqn_v2/accumulated_stats.joblib` if you
need to resume rather than evaluate.
