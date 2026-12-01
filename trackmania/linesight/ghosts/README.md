# Ghost files

Downloaded or self-driven ghosts used to build reference lines. The v5
installer copies the reference here automatically; keep the originals here
too, so a line can always be rebuilt.

| Name pattern | Meaning |
|---|---|
| `A13-Race_WR_<driver>_<time>.Replay.Gbx` | the world-record shortcut ghost, the source of `maps/A13-Race_0.5m_cl_wr.npy` |
| `A13-Race_ALT_<driver>_<time>.Replay.Gbx` | the slower alternative route, kept as the comparison that exposed the reversal |
| `A13-Race_V5_<driver>_<time>.Replay.Gbx` | the normal-route reference for the v5 finetune |

Rules:

- `<time>` is the ghost's race time in seconds with three decimals, for
  example `26.400`.
- The map must be `A13-Race`, UID `K27AW3HYV47qqqXentunIoUERu8`.
- `scripts/install_v5_line.py` checks the map, the route (finish zone 5,872,
  forward only, no jumps), the 45 m tracking limit and the final-straight
  corridor before it installs a line.
- Do not rename or edit a stored ghost; add a new file instead.
