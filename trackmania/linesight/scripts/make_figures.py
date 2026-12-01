"""Build the telemetry comparison figure for the project report.

Why a hand written SVG and not matplotlib: matplotlib rasterises with a
native extension that crashes on this machine (STATUS_DLL_NOT_FOUND on
fig.canvas.draw()), so the upstream plotting path cannot run here.

The figure compares three policies on the same map:
  the 32.33 s reference lap, the saved policy, and the collapsed policy
that the training produced on 2026-11-12.

Usage:
    python scripts/make_figures.py --out docs/figures/a13-telemetry-comparison.html
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BRAKE_ACTIONS = {6, 7, 8, 9, 10, 11}
ZONE_MIN = 0
ZONE_MAX = 5872
BANDS = [(0, 1000, "start"), (1000, 3200, "loop"), (3200, 4400, "ramp"), (4400, 5150, "diagonal and tube"),
         (5150, 5450, "descent"), (5450, 5750, "boost"), (5750, 5872, "final straight")]

SOURCES = [
    ("reference", "logs/telemetry/replay_32330_show_2320.jsonl", "#2e7d32"),
    ("saved policy", "logs/telemetry/v2_final_check_1040.jsonl", "#1565c0"),
    ("collapsed policy", "logs/telemetry/phaseC_collapsed_0318.jsonl", "#c62828"),
]


def load(rel_path):
    path = ROOT / rel_path
    if not path.exists():
        return None
    rows = []
    for raw in path.open(encoding="utf-8"):
        raw = raw.strip()
        if not raw:
            continue
        obj = json.loads(raw)
        rows.extend(obj.get("rows", []))
    return rows


def band_stats(rows):
    """Per band: the mean speed, the brake duty and the mean lateral offset."""
    out = []
    for lo, hi, name in BANDS:
        inside = [r for r in rows if lo <= int(r["zone"]) <= hi]
        if not inside:
            out.append({"name": name, "lo": lo, "hi": hi, "n": 0})
            continue
        speed = sum(float(r["speed"]) for r in inside) / len(inside)
        brake = sum(1 for r in inside if int(r["action"]) in BRAKE_ACTIONS) / len(inside) * 100.0
        offset = sum(float(r["lat_offset_m"]) for r in inside) / len(inside)
        out.append({"name": name, "lo": lo, "hi": hi, "n": len(inside), "speed": speed, "brake": brake, "offset": offset})
    return out


def panel(data, key, title, unit, maximum, height=210, centred=False):
    """One horizontal bar chart, one row per band.

    With centred=True the zero is in the middle of the plot, which is what a
    signed quantity such as the lateral offset needs.
    """
    width = 900
    left = 190
    right = 60
    plot_width = width - left - right
    top = 34
    row_height = (height - top - 12) / len(BANDS)
    zero = left + plot_width / 2 if centred else left
    scale = (plot_width / 2) / maximum if centred else plot_width / maximum
    parts = [
        f'<text x="{left}" y="20" class="panel-title">{title}</text>',
    ]
    if centred:
        parts.append(
            f'<line x1="{zero:.1f}" y1="{top - 6}" x2="{zero:.1f}" y2="{height - 6}" class="axis"/>'
        )
    for index, band in enumerate(data):
        value = band.get(key)
        y = top + index * row_height
        parts.append(f'<text x="{left - 10}" y="{y + row_height * 0.68:.1f}" class="label">{band["name"]}</text>')
        parts.append(
            f'<rect x="{left}" y="{y + 6:.1f}" width="{plot_width}" height="{row_height - 16:.1f}" class="track" rx="3"/>'
        )
        if value is None:
            continue
        colour = "#9e9e9e" if band.get("n", 0) == 0 else band["colour"]
        bar = abs(value) * scale
        if value < 0:
            bar_x = zero - bar
            label_x = zero - bar - 8
            anchor = "end"
        else:
            bar_x = zero
            label_x = zero + bar + 8
            anchor = "start"
        parts.append(
            f'<rect x="{bar_x:.1f}" y="{y + 6:.1f}" width="{bar:.1f}" height="{row_height - 16:.1f}" fill="{colour}" rx="3"/>'
        )
        parts.append(
            f'<text x="{label_x:.1f}" y="{y + row_height * 0.68:.1f}" class="value" text-anchor="{anchor}">'
            f'{value:.1f} {unit}</text>'
        )
    return f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}">{"".join(parts)}</svg>'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "figures" / "a13-telemetry-comparison.html")
    args = parser.parse_args()

    datasets = []
    for label, rel_path, colour in SOURCES:
        rows = load(rel_path)
        if not rows:
            continue
        stats = band_stats(rows)
        for band in stats:
            band["colour"] = colour
        datasets.append({"label": label, "colour": colour, "bands": stats, "rows": len(rows)})

    if not datasets:
        print("no telemetry found")
        return 1

    legend = "".join(
        f'<span class="legend"><i style="background:{d["colour"]}"></i>{d["label"]} ({d["rows"]} frames)</span>'
        for d in datasets
    )

    body = []
    for dataset in datasets:
        body.append(f'<h2>{dataset["label"]}</h2>')
        body.append(panel(dataset["bands"], "speed", "Mean speed per band", "m/s", 130))
        body.append(panel(dataset["bands"], "brake", "Brake duty per band", "%", 100))
        body.append(panel(dataset["bands"], "offset", "Mean lateral offset from the racing line (left positive, right negative)", "m", 12, centred=True))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>A13-Race telemetry comparison</title>
<style>
  :root {{ color-scheme: light; }}
  body {{ background: #ffffff; color: #16191d; font-family: "Segoe UI", system-ui, sans-serif; margin: 0; padding: 28px 34px; }}
  h1 {{ font-size: 26px; margin: 0 0 4px 0; font-weight: 650; }}
  p.sub {{ margin: 0 0 18px 0; color: #5b6470; font-size: 14px; }}
  .legend {{ display: inline-flex; align-items: center; margin-right: 26px; font-size: 14px; color: #33383f; }}
  .legend i {{ display: inline-block; width: 13px; height: 13px; border-radius: 3px; margin-right: 7px; vertical-align: -1px; }}
  h2 {{ font-size: 17px; margin: 26px 0 4px 0; font-weight: 600; }}
  svg {{ display: block; }}
  .panel-title {{ font-size: 14px; fill: #16191d; font-weight: 600; }}
  .label {{ font-size: 13px; fill: #33383f; text-anchor: end; }}
  .value {{ font-size: 12px; fill: #5b6470; }}
  .track {{ fill: #f0f2f5; }}
  .foot {{ margin-top: 22px; font-size: 12.5px; color: #6b7480; max-width: 900px; line-height: 1.5; }}
</style>
</head>
<body>
  <h1>A13-Race: what the three policies do on the same map</h1>
  <p class="sub">Bands are the map sections. The reference is the 32.33 s lap, the saved policy is the verified 18:20 weights, the collapsed policy is what the training produced on 2026-11-12.</p>
  <p>{legend}</p>
  {"".join(body)}
  <p class="foot">The saved policy brakes 45 to 49 percent of its frames in the descent (the fly window) where the reference lap brakes 0 percent, and it carries a quarter of the reference's braking into the final straight, so it arrives at the arch at 40 m/s instead of 97. The collapsed policy stops braking in the descent entirely, flies it, lands to the right of the line and dies in the boost section, where its mean speed collapses to 8.9 m/s on the final straight. The lateral offset shows the reference lap on the racing line and the saved policy about 6 m to its left in the boost section.</p>
</body>
</html>
"""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"written {args.out} ({len(html)} bytes), datasets: {[d['label'] for d in datasets]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())


