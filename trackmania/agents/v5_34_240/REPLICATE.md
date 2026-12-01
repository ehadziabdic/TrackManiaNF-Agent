# v5 best agent - replication bundle

This folder is the frozen record of the best **v5** agent: **34.240 s** from the
start line at frame 7,507,046 (19 Nov 2026). v5 was the second of the two main
agents kept at wrap-up. See `../../../docs/trackmania/` for the full history.

## The distinction between the two kept agents

| Agent | Best lap | Reference line | How the line was built |
|---|---|---|---|
| `v2_32_330` | **32.330 s** | `A13-Race_0.5m_cl_ext3.npy` | Uniform line (evenly spaced centerline, author-style racing line). v2 learned on that uniform/ext3 line and set the agent record. |
| `v5_34_240` (this folder) | **34.240 s** | `A13-Race_0.5m_cl_v5.npy` | Built from Emin's **31.430 s PB ghost** (the personal-best replay). v5 was trained on the user's best-ghost line; its own best lap is 34.240 s, so it never beat v2's 32.330 s, but it is the only lineage grounded in Emin's driving. |

In short: **v2 follows the uniform line; v5 was trained on Emin's best ghost.**
Both lines target the same A13-Race map and coexist as the two preserved agents.
No agent beat the 31.430 s ghost itself.

## Files

| File | Purpose |
|---|---|
| `config.py` | The frozen v5 deliverable recipe, SHA-256 `05E4C65B8FAA360EA816465D4F0F095423C843ED339FDFFDB77FD89FFCB5C0CB`. `run_name="a13_iqn_v5"`, reference line `A13-Race_0.5m_cl_v5.npy`, `n_steps=3`, `batch_size=512`, `first_action_perturbation_probability=1.0`, `launch_assist_max_actions=1_000_000`, no-vcp cutoff 15_000 ms, `takeoff_shaping_enabled=False`. |
| `weights1.torch`, `weights2.torch` | IQN online/target networks at the 34.240 s checkpoint. `weights1.torch` SHA-256 `2BD97758AD38A5E447D7E7EB78C57E7019F79685CEC4A75842963BE0F5D599BB`. |
| `optimizer1.torch`, `scaler.torch` | RAdam optimizer and scaler state. |
| `accumulated_stats.joblib`, `curriculum_0.pkl`, `curriculum_1.pkl` | Frame/batch counters and curriculum state needed to resume exactly. |
| `best_run/A13_34_240.inputs` | Recorded input sequence of the 34.240 s lap. |
| `best_run/q_values.joblib`, `best_run/config.bak.py` | Q-values and original config from that lap. |
| `map/A13-Race_0.5m_cl_v5.npy` | The PB-ghost-derived reference line (SHA-256 `2D118317FFF1F3D4AAE3FA611ADAD10D3CE1A7D79084B4601EC656B47468AC25`). |
| `map/A13-Race.Challenge.Gbx` | Game map file. |

A full history of slower best runs (34.480 s through 59.520 s) lives in the
frozen project at `linesight/save/a13_iqn_v5_backup_20261119_finalseed/best_runs/`.

## Verify integrity

```powershell
$expected = '2BD97758AD38A5E447D7E7EB78C57E7019F79685CEC4A75842963BE0F5D599BB'
(Get-FileHash weights1.torch -Algorithm SHA256).Hash -eq $expected
(Get-FileHash config.py -Algorithm SHA256).Hash -eq '05E4C65B8FAA360EA816465D4F0F095423C843ED339FDFFDB77FD89FFCB5C0CB'
(Get-FileHash map/A13-Race_0.5m_cl_v5.npy -Algorithm SHA256).Hash -eq '2D118317FFF1F3D4AAE3FA611ADAD10D3CE1A7D79084B4601EC656B47468AC25'
```

## Replicate

1. Copy `config.py` into `linesight/config_files/config_v5_replication.py`.
2. Copy the seven checkpoint/config files into
   `linesight/save/a13_iqn_v5_replication/`.
3. From `trackmania/linesight`, launch:
   `powershell -File scripts/start_real_run.ps1 -Config config_v5_replication`.
4. For a clean lap without training, replay `best_run/A13_34_240.inputs`
   against `map/A13-Race.Challenge.Gbx` with the v5 line loaded.

Caveat recorded in the docs: later resumed segments produced a 33.920 s lap,
but it started from a curriculum state, not the start line, so the verified
line-start best for v5 remains 34.240 s.
