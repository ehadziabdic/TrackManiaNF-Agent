"""Dump a ghost's raw records so the route can be read directly."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pygbx import Gbx, GbxType  # noqa: E402


def main():
    path = Path(sys.argv[1])
    gbx = Gbx(str(path))
    ghosts = gbx.get_classes_by_ids([GbxType.CTN_GHOST])
    print(f"{len(ghosts)} ghosts in {path.name}")
    for g in ghosts:
        print(f"  race_time {g.race_time} ms, records {len(g.records)}, period {g.sample_period}")
    ghost = min(ghosts, key=lambda g: g.race_time)
    pos = np.array([[r.position.x, r.position.y, r.position.z] for r in ghost.records])
    print(f"\nrecords: {len(pos)}")
    print("  idx     t(s)        x        y        z     dx/step")
    step = max(1, len(pos) // 40)
    for i in range(0, len(pos), step):
        d = np.linalg.norm(pos[i] - pos[i - 1]) if i else 0.0
        print(f"  {i:4d} {i * ghost.sample_period / 1000:8.2f} {pos[i,0]:8.1f} {pos[i,1]:8.1f} {pos[i,2]:8.1f} {d:9.2f}")
    i = len(pos) - 1
    d = np.linalg.norm(pos[i] - pos[i - 1])
    print(f"  {i:4d} {i * ghost.sample_period / 1000:8.2f} {pos[i,0]:8.1f} {pos[i,1]:8.1f} {pos[i,2]:8.1f} {d:9.2f}")
    print(f"\nx range {pos[:,0].min():.1f} to {pos[:,0].max():.1f}")
    print(f"y range {pos[:,1].min():.1f} to {pos[:,1].max():.1f}")
    print(f"z range {pos[:,2].min():.1f} to {pos[:,2].max():.1f}")
    print(f"path length {np.linalg.norm(np.diff(pos, axis=0), axis=1).sum():.1f} m")
    print(f"first position {pos[0]}, last {pos[-1]}")


if __name__ == "__main__":
    main()
