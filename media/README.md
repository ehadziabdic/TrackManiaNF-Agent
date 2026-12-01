# Media folder

This folder holds screenshots, clips and diagrams referenced by the Trackmania
documentation in `../docs/trackmania/`. Nothing has been generated yet: the
documentation marks each missing item with a `[PLACEHOLDER: ...]` marker.

## What to capture

| File to add | What it shows | How |
|---|---|---|
| `a13_track_overview.png` | The A13-Race map and reference line | TrackMania editor or a top-down capture of `trackmania/agents/v2_32_330/map/A13-Race.Challenge.Gbx` |
| `lap_32_330_replay.mp4` | The 32.330 s from-line lap | Replay the recorded inputs `trackmania/agents/v2_32_330/best_run/A13_32_330.inputs` against the map, screen-record |
| `ghost_comparison.png` | 31.430 s PB ghost vs 32.330 s agent lap | Overlay both ghosts in TrackMania |
| `learning_curves.png` | Best lap / finish rate over frames for v2 and v5 | Export from `trackmania/linesight/tensorboard/` |
| `iqn_architecture.svg` | IQN + DDQN network and dueling heads | Draw from `trackmania/linesight/docs/RECONSTRUCT.md` |
| `reward_pipeline.svg` | Observation -> reward shaping -> buffer -> learner flow | Draw from `trackmania/linesight/trackmania_rl/buffer_management.py` |

Place files here with the exact names above; the docs links will resolve once
they exist. Do not edit the frozen `trackmania/linesight` project to add media.
