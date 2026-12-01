"""Build maps/A13-Race_0.5m_cl_ext5.npy: the reference line retargeted to the
32.33 s reference lap in the final sector.

Why: the policy faithfully follows the reference line, and the reference line
is not the racing line. In the tube our line is at x=369 while the fast lap
runs x=357, and in the boost section our line is at x=366 while the fast lap
runs x=380. So the policy is taught the inner lane, drifts left on the final
straight and hits the left barrier at zone 5771.

Only the final sector is replaced (zones 4400 to 5900), because that is where
the deviations are and because the map's only checkpoints are at the start
(zone 30), the middle (zone 1343) and the finish arch (zone 5872), so the
line must stay put where the checkpoints constrain it. The transition is
blended over 200 zones to avoid a kink.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\build_ext5_line.py
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from trackmania_rl import map_loader  # noqa: E402

EXT4 = ROOT / "maps" / "A13-Race_0.5m_cl_ext4.npy"
EXT5 = ROOT / "maps" / "A13-Race_0.5m_cl_ext5.npy"
REPLAY = ROOT / "logs" / "telemetry" / "best_32330_replay.jsonl"

BLEND_START = 4400
BLEND_END = 4600
TAIL_BLEND_START = 5820
TAIL_BLEND_END = 5900

line4 = np.load(EXT4)
print("ext4 rows:", line4.shape)

rows = []
for raw in open(REPLAY, encoding="utf-8"):
    raw = raw.strip()
    if raw:
        rows.extend(json.loads(raw).get("rows") or [])
print("reference lap rows:", len(rows))

by_zone = {}
for r in rows:
    by_zone.setdefault(int(r["zone"]), []).append(r)

zones = sorted(by_zone)
fast_x = np.array([np.mean([p["pos"][0] for p in by_zone[z]]) for z in zones])
fast_y = np.array([np.mean([p["pos"][1] for p in by_zone[z]]) for z in zones])
fast_z = np.array([np.mean([p["pos"][2] for p in by_zone[z]]) for z in zones])
zone_array = np.array(zones, dtype=float)
print(
    "reference lap zone coverage:",
    int(zone_array.min()),
    "to",
    int(zone_array.max()),
    "with",
    len(zones),
    "distinct zones",
)

line5 = line4.copy()


def fast_at(zone: float):
    return (
        float(np.interp(zone, zone_array, fast_x)),
        float(np.interp(zone, zone_array, fast_y)),
        float(np.interp(zone, zone_array, fast_z)),
    )


def blend(zone: int):
    """Weight of the reference path, 0 on the old line, 1 on the fast path."""
    if zone <= BLEND_START or zone >= TAIL_BLEND_END:
        return 0.0
    if zone < BLEND_END:
        return (zone - BLEND_START) / (BLEND_END - BLEND_START)
    if zone <= TAIL_BLEND_START:
        return 1.0
    return (TAIL_BLEND_END - zone) / (TAIL_BLEND_END - TAIL_BLEND_START)


max_dev = 0.0
max_dev_zone = 0
for row in range(line5.shape[0]):
    zone = row + 1
    w = blend(zone)
    if w <= 0.0:
        continue
    fx, fy, fz = fast_at(zone)
    old = line5[row].copy()
    # Only the lateral coordinate is taken from the reference lap. Its height
    # is not: the fast lap flies up to 8.9 m above the road in the descent, and
    # a line that floats above the road would make a grounded car look like it
    # is falling off the world (the final-straight rule compares the car height
    # with the line height). Its along-track coordinate is not either: the
    # fast lap's z sits up to 12 m from ext4's z at the same zone, which would
    # shift the zone-to-position mapping and move the finish arch from zone
    # 5872 to 5886.
    new = np.array([old[0] + w * (fx - old[0]), old[1], old[2]])
    line5[row] = new
    dev = float(np.linalg.norm(new - old))
    if dev > max_dev:
        max_dev = dev
        max_dev_zone = zone

print("largest single-row deviation from ext4: %.2f m at zone %d" % (max_dev, max_dev_zone))

print()
print("zone    ext4_x  ext5_x   fast_x    ext4_y  ext5_y   fast_y    ext4_z   ext5_z   fast_z")
for zone in range(4400, 5901, 50):
    row = zone - 1
    if row >= line5.shape[0]:
        break
    fx, fy, fz = fast_at(zone)
    print(
        f"{zone:5d} {line4[row][0]:8.2f} {line5[row][0]:8.2f} {fx:9.2f} "
        f"{line4[row][1]:8.2f} {line5[row][1]:8.2f} {fy:8.2f} "
        f"{line4[row][2]:8.2f} {line5[row][2]:8.2f} {fz:8.2f}"
    )

np.save(EXT5, line5)
print()
print("written:", EXT5)

# The finish arch must still be matched by the line, or the checkpoint sync
# and the finish zone lookup break.
zone_centers5 = map_loader.load_next_map_zone_centers(EXT5.name, ROOT)
finish_idx = map_loader.find_finish_zone_idx(zone_centers5, '"A13-Race.Challenge.Gbx"')
arch = np.array([368.0, 168.0, 304.0])
print("finish zone index with ext5:", finish_idx)
print("distance from the line at the finish zone to the arch: %.2f m" % float(
    np.linalg.norm(zone_centers5[finish_idx] - arch)
))
steps = np.linalg.norm(np.diff(zone_centers5[100:5900], axis=0), axis=1)
print("zone spacing with ext5: min %.3f max %.3f mean %.3f" % (steps.min(), steps.max(), steps.mean()))

