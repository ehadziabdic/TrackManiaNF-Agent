"""Draw the WR reference line as a report-ready figure.

The line is the 0.5 m centreline in maps/A13-Race_0.5m_cl_wr.npy, built from
Axell's 26.400 s ghost. Two panels:

  plan view      x east, y north, true aspect, so the out-and-back shape and
                 the shortcut crossing stay honest
  height profile distance along the line against height, which is where the
                 ramp, the flight and the landing are readable

matplotlib is not used on purpose: it crashes on this machine with
STATUS_DLL_NOT_FOUND when the canvas draws (see scripts/make_figures.py), so
the figure is drawn with Pillow.

Usage:
    python scripts/plot_reference_line.py
    python scripts/plot_reference_line.py --out docs/figures/other.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LINE = ROOT / "maps" / "A13-Race_0.5m_cl_wr.npy"
DEFAULT_OUT = ROOT / "docs" / "figures" / "a13-wr-reference-line.png"

# The five phases of the run, cut at the points that matter.
PHASES = [
    (0, 650, (21, 101, 192), "start to CP1"),
    (650, 1590, (46, 125, 50), "CP1 to ramp"),
    (1590, 1820, (239, 108, 0), "ramp to takeoff"),
    (1820, 2030, (198, 40, 40), "shortcut flight"),
    (2030, 2164, (106, 27, 154), "landing to finish"),
]

# Number, distance, name. The colour is the phase that starts at this point.
MARKERS = [
    (0, "start", (21, 101, 192)),
    (650, "CP1", (46, 125, 50)),
    (1590, "ramp", (239, 108, 0)),
    (1820, "takeoff", (198, 40, 40)),
    (2030, "landing", (106, 27, 154)),
    (2164, "finish", (60, 60, 60)),
]

INK = (32, 34, 38)
MUTED = (105, 110, 118)
GRID = (228, 230, 234)
PAPER = (252, 252, 250)
TRACK = (208, 211, 216)


def font(size, bold=False):
    name = "segoeuib.ttf" if bold else "segoeui.ttf"
    return ImageFont.truetype(f"C:/Windows/Fonts/{name}", size)


def load_line(path):
    points = np.load(path)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"{path} is not an (n, 3) array: {points.shape}")
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return points, distance


def draw_polyline(draw, xy, color, width):
    if len(xy) >= 2:
        draw.line(xy, fill=color, width=width, joint="curve")


def draw_number(draw, cx, cy, number, color, radius=13):
    draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=color, outline=PAPER, width=2)
    text = str(number)
    f = font(15, bold=True)
    box = draw.textbbox((0, 0), text, font=f)
    draw.text((cx - (box[2] - box[0]) / 2, cy - (box[3] - box[1]) / 2 - 1), text, font=f, fill=PAPER)


def plan_panel(draw, points, distance, left, top, width, height):
    x, y = points[:, 0], points[:, 1]
    scale = min(width / (x.max() - x.min()), height / (y.max() - y.min()))
    ox = left + (width - (x.max() - x.min()) * scale) / 2
    oy = top + (height - (y.max() - y.min()) * scale) / 2
    px = lambda value: ox + (value - x.min()) * scale
    py = lambda value: oy + height - (value - y.min()) * scale - (height - (y.max() - y.min()) * scale)

    draw.text((left, top - 30), "Plan view, true aspect (x east, y north)", font=font(18, bold=True), fill=INK)
    draw_polyline(draw, [(px(a), py(b)) for a, b in zip(x, y)], TRACK, 11)
    for lo, hi, color, _ in PHASES:
        mask = (distance >= lo) & (distance <= hi)
        draw_polyline(draw, [(px(a), py(b)) for a, b in zip(x[mask], y[mask])], color, 4)
    # Direction arrows every 250 m, so the out-and-back overlap reads correctly.
    for target in range(200, int(distance[-1]), 250):
        index = int(np.argmin(abs(distance - target)))
        if index + 6 >= len(points):
            continue
        ax, ay = px(x[index]), py(y[index])
        bx, by = px(x[index + 6]), py(y[index + 6])
        length = max(1e-6, ((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5)
        ux, uy = (bx - ax) / length, (by - ay) / length
        draw.polygon(
            [(ax + ux * 7, ay + uy * 7), (ax - uy * 5 - ux * 3, ay + ux * 5 - uy * 3),
             (ax + uy * 5 - ux * 3, ay - ux * 5 - uy * 3)],
            fill=INK,
        )
    for number, (target, _, color) in enumerate(MARKERS, start=1):
        index = int(np.argmin(abs(distance - target)))
        cx, cy = px(x[index]), py(y[index])
        # Landing and finish sit almost on top of each other in plan view, so
        # the circles are nudged apart and a leader keeps the true point.
        if target == 2030:
            draw.line([(cx, cy), (cx, cy - 16)], fill=(120, 120, 120), width=1)
            cy -= 18
        elif target == 2164:
            draw.line([(cx, cy), (cx, cy + 16)], fill=(120, 120, 120), width=1)
            cy += 18
        draw_number(draw, cx, cy, number, color)

    # A scale bar, because the plan is a true-aspect projection.
    bar = 200 * scale
    bx, by = left, top + height + 6
    draw.line([(bx, by), (bx + bar, by)], fill=INK, width=3)
    draw.text((bx + bar / 2 - 18, by + 4), "200 m", font=font(14), fill=MUTED)


def profile_panel(draw, points, distance, left, top, width, height):
    z = points[:, 2]
    lo, hi = z.min() - 12, z.max() + 12
    px = lambda value: left + (value / distance[-1]) * width
    py = lambda value: top + height - (value - lo) / (hi - lo) * height

    draw.text((left, top - 30), "Height along the line (distance against height)",
              font=font(18, bold=True), fill=INK)
    for tick in range(150, 551, 50):
        yy = py(tick)
        draw.line([(left, yy), (left + width, yy)], fill=GRID, width=1)
        draw.text((left - 42, yy - 9), str(tick), font=font(15), fill=MUTED)
    for tick in range(0, 2200, 250):
        xx = px(tick)
        draw.line([(xx, top), (xx, top + height)], fill=GRID, width=1)
        draw.text((xx - 14, top + height + 8), str(tick), font=font(15), fill=MUTED)
    draw.text((left + width / 2 - 55, top + height + 32), "metres along the line",
              font=font(14), fill=MUTED)
    draw.text((left - 40, top - 26), "m", font=font(14), fill=MUTED)

    # The flight band makes the shortcut obvious even at a glance.
    flight_lo, flight_hi = 1820, 2030
    draw.rectangle([px(flight_lo), top, px(flight_hi), top + height], fill=(250, 232, 232))
    draw.line([(px(flight_lo), top), (px(flight_lo), top + height)], fill=(198, 40, 40), width=1)
    draw.line([(px(flight_hi), top), (px(flight_hi), top + height)], fill=(198, 40, 40), width=1)
    label = "shortcut flight"
    lx = px(flight_lo) + 8
    ly = top + height - 28
    box = draw.textbbox((lx, ly), label, font=font(14))
    draw.rectangle([box[0] - 3, box[1] - 2, box[2] + 3, box[3] + 2], fill=PAPER)
    draw.text((lx, ly), label, font=font(14), fill=(150, 30, 30))

    draw_polyline(draw, [(px(a), py(b)) for a, b in zip(distance, z)], TRACK, 9)
    for lo_d, hi_d, color, _ in PHASES:
        mask = (distance >= lo_d) & (distance <= hi_d)
        draw_polyline(draw, [(px(a), py(b)) for a, b in zip(distance[mask], z[mask])], color, 3)

    for number, (target, _, color) in enumerate(MARKERS, start=1):
        index = int(np.argmin(abs(distance - target)))
        draw_number(draw, px(distance[index]), py(z[index]), number, color)


def legend(draw, left, top, width):
    # Two rows, one item per marker in the phase colour, so the numbered
    # circles and the phase boundaries explain each other.
    per_row = 3
    column = width / per_row
    for number, (target, name, color) in enumerate(MARKERS, start=1):
        row = (number - 1) // per_row
        col = (number - 1) % per_row
        x = left + col * column
        y = top + row * 30
        draw.rectangle([x, y + 2, x + 12, y + 14], fill=color)
        draw.text((x + 20, y - 2), f"{number}  {name}  {target:,} m", font=font(15), fill=INK)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--line", type=Path, default=DEFAULT_LINE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    points, distance = load_line(args.line)
    width, height = 1200, 900
    image = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(image)

    draw.text((48, 22), "A13-Race, the world record reference line", font=font(26, bold=True), fill=INK)
    draw.text(
        (48, 58),
        f"{len(points):,} points at 0.5 m spacing, {distance[-1]:,.1f} m long, "
        "built from Axell's 26.400 s ghost",
        font=font(14),
        fill=MUTED,
    )

    plan_panel(draw, points, distance, left=48, top=120, width=1104, height=220)
    profile_panel(draw, points, distance, left=48, top=480, width=1104, height=280)
    legend(draw, 56, 812, 1090)
    draw.text((56, 866), "Colours separate the five phases; numbered circles mark the key points.",
              font=font(12), fill=MUTED)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.out)
    print(f"wrote {args.out} ({image.width}x{image.height})")
    print(f"line: {len(points)} points, {distance[-1]:.2f} m")
    for target, name, _ in MARKERS:
        index = int(np.argmin(abs(distance - target)))
        print(f"  {name:8s} {distance[index]:7.1f} m  index {index:4d}  xyz "
              f"({points[index, 0]:.1f}, {points[index, 1]:.1f}, {points[index, 2]:.1f})")


if __name__ == "__main__":
    main()
