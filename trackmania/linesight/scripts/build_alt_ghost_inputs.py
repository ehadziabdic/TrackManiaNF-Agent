"""Convert a TrackMania ghost's digital control track into a Linesight .inputs file.

Only key-state events are used. Procedural fields such as position, heading and
speed are deliberately ignored, because this is a conversion of the expert's
inputs, not a reconstruction of its physics.

The output format is accepted by scripts/telemetry_driver.py --replay:
    <start-s>-<end-s> press <up|down|left|right>

Usage:
    python scripts/build_alt_ghost_inputs.py --ghost ghosts/A13-Race_ALT_Wirtual_28.080.Replay.Gbx
    python scripts/build_alt_ghost_inputs.py --ghost <path> --out ghosts/<name>.inputs --check
"""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from pygbx import Gbx

KEY_TO_BUTTON = {
    "Accelerate": "up",
    "Brake": "down",
    "SteerLeft": "left",
    "SteerRight": "right",
}


def control_intervals(events, events_duration_ms):
    intervals = {}
    for name in KEY_TO_BUTTON:
        current = None
        out = []
        for event in sorted(events, key=lambda item: item.time):
            if event.event_name != name:
                continue
            if event.time < 0 or event.time > events_duration_ms:
                raise ValueError(f"event {event.event_name} time {event.time} is outside the recording")
            if bool(event.enabled):
                if current is not None:
                    raise ValueError(f"{name} has two starts without an end")
                current = event.time
            else:
                if current is None:
                    raise ValueError(f"{name} has an end without a start at {event.time}")
                if event.time > current:
                    out.append((current, event.time))
                current = None
        if current is not None:
            if current < events_duration_ms:
                out.append((current, events_duration_ms))
        intervals[name] = out
    return intervals


def overlapping_actions(intervals):
    """Return overlapping non-fake actions. They are allowed by inputs, but worth reporting."""
    overlaps = []
    items = [(name, start, end) for name, spans in intervals.items() for start, end in spans]
    for i, (name, start, end) in enumerate(items):
        for other_name, other_start, other_end in items[i + 1 :]:
            if name == other_name:
                continue
            if max(start, other_start) < min(end, other_end):
                overlaps.append((name, other_name, max(start, other_start), min(end, other_end)))
    return overlaps


def build_lines(intervals):
    lines = []
    for name, spans in sorted(intervals.items()):
        button = KEY_TO_BUTTON[name]
        for start_ms, end_ms in spans:
            lines.append((start_ms, end_ms, button))
    lines.sort(key=lambda item: (item[0], item[1], item[2]))
    return [f"{start / 1000:.2f}-{end / 1000:.2f} press {button}" for start, end, button in lines]


def load_control_track(ghost_path: Path):
    gbx = Gbx(str(ghost_path))
    ghosts = list(gbx.classes.values())
    ghost = next((item for item in ghosts if hasattr(item, "control_entries")), None)
    if ghost is None:
        raise SystemExit(f"no ghost control track inside {ghost_path}")
    return ghost.control_entries, int(getattr(ghost, "events_duration", ghost.race_time)), getattr(ghost, "control_names", [])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ghost", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--check", action="store_true", help="parse and report, do not write the file")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing .inputs file")
    args = parser.parse_args()
    args.out = args.out or args.ghost.with_suffix(".inputs")

    events, duration, names = load_control_track(args.ghost)
    intervals = control_intervals(events, duration)
    lines = build_lines(intervals)
    overlaps = overlapping_actions(intervals)
    sub50 = [(name, s, e) for name, spans in intervals.items() for s, e in spans if e - s < 50]

    print(f"ghost: {args.ghost}")
    print(f"control names: {names}")
    print(f"control events: {len(events)}, duration: {duration} ms")
    for name, spans in intervals.items():
        print(f"  {name}: {len(spans)} intervals, total {sum(e - s for s, e in spans)} ms")
    print(f"overlap: {len(overlaps)} pairs")
    for name, other, start, end in overlaps:
        print(f"  {name} + {other}: {start}-{end} ms")
    print(f"sub-50 ms presses: {len(sub50)} (replay frame rate is 50 ms)")
    print(" ", ", ".join(f"{name} {s}-{e}" for name, s, e in sub50) or "none")

    if args.check:
        print("check only: no file written")
        return
    if args.out.exists() and not args.overwrite:
        raise SystemExit(f"output already exists: {args.out}; pass --overwrite to replace it")
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: {len(lines)} key intervals")


if __name__ == "__main__":
    main()
