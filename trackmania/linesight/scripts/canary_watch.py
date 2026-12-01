"""Read the live TensorBoard scalars of the A13 run and print a canary report.

Why: during the canary the question is always the same one: did the policy
hold? The finish rate, the loss and the gradient numbers are in the
TensorBoard event files, and reading them by hand every ten minutes is slow
and error prone.

Usage:
    python scripts/canary_watch.py
    python scripts/canary_watch.py --tail 12 --run a13_iqn_v2_3
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TENSORBOARD_DIR = ROOT / "tensorboard"

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
except ImportError:  # pragma: no cover - the environment always has it
    print("tensorboard is not installed in this interpreter", file=sys.stderr)
    sys.exit(2)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=str, default=None, help="the tensorboard run folder, default: newest")
    parser.add_argument("--tail", type=int, default=10, help="how many points to print per series")
    parser.add_argument("--tag-filter", type=str, default="", help="only print tags containing this text")
    parser.add_argument("--gate", action="store_true", help="print the canary gate verdict and exit")
    parser.add_argument("--gate-eval-points", type=int, default=10, help="how many eval points the gate uses")
    parser.add_argument("--gate-explo-points", type=int, default=50, help="how many explo points the gate uses")
    parser.add_argument(
        "--min-step",
        type=int,
        default=12_943_947,
        help="the frame counter of the restored checkpoint, points below it belong to older runs",
    )
    return parser.parse_args()


def find_run_folder(run_name):
    if run_name:
        return TENSORBOARD_DIR / run_name
    folders = [p for p in TENSORBOARD_DIR.iterdir() if p.is_dir() and list(p.glob("events.out.tfevents*"))]
    if not folders:
        return None
    newest = max(folders, key=lambda p: max(f.stat().st_mtime for f in p.glob("events.out.tfevents*")))
    return newest


def load_series(folder):
    accumulator = EventAccumulator(str(folder))
    accumulator.Reload()
    return accumulator


def print_series(accumulator, tag, tail):
    events = accumulator.Scalars(tag)
    if not events:
        return None
    points = events[-tail:]
    values = [event.value for event in points]
    steps = [event.step for event in points]
    print(f"  {tag}")
    print(f"    steps {steps[0]} -> {steps[-1]}   last {values[-1]:.6g}")
    print("    " + "  ".join(f"{value:.4g}" for value in values))
    return values


def print_gate(accumulator, eval_points, explo_points, min_step):
    """Apply the canary gate to the live scalars.

    Gate (from the recovery plan):
        eval finish rate at or above 70 percent over the last points -> PASS
        eval finish rate below 50 percent -> FAIL, stop and roll back
        in between -> WATCH, keep the run going and look again

    The frame counter was rolled back when the run was restored, so points of
    the old run can have a higher step than the new one. The points are taken
    in insertion order (the newest last) and only points at or after min_step
    are counted, so the verdict is about the current run.
    """
    tags = accumulator.Tags().get("scalars", [])

    def recent(tag, count):
        if tag is None:
            return []
        events = [event for event in accumulator.Scalars(tag) if event.step >= min_step]
        return events[-count:]

    eval_tag = next((t for t in tags if t.startswith("eval_race_finished")), None)
    explo_tag = next((t for t in tags if t.startswith("explo_race_finished")), None)
    if eval_tag is None:
        print("no eval finish series yet")
        return
    eval_events = recent(eval_tag, eval_points)
    eval_values = [event.value for event in eval_events]
    eval_rate = sum(eval_values) / len(eval_values) if eval_values else 0.0
    print(f"eval finish rate over the last {len(eval_values)} points: {eval_rate * 100:.1f} percent")
    if eval_events:
        print(f"  (points at steps {eval_events[0].step} to {eval_events[-1].step})")
    explo_events = recent(explo_tag, explo_points)
    explo_values = [event.value for event in explo_events]
    if explo_values:
        print(f"explo finish rate over the last {len(explo_values)} points: {sum(explo_values) / len(explo_values) * 100:.1f} percent")

    for tag in tags:
        if "cumul_number_frames_played" in tag:
            frames = [event for event in accumulator.Scalars(tag) if event.step >= min_step]
            if frames:
                print(f"frames played: {frames[-1].value:,.0f}")
        if tag == "learning_rate":
            rates = [event for event in accumulator.Scalars(tag) if event.step >= min_step]
            if rates:
                print(f"learning rate: {rates[-1].value:.3e}")
        if tag == "grad_norm_history_d98":
            norms = [event for event in accumulator.Scalars(tag) if event.step >= min_step]
            if norms:
                print(f"gradient norm d98: {norms[-1].value:,.0f}")
        if tag == "loss":
            losses = [event for event in accumulator.Scalars(tag) if event.step >= min_step]
            if losses:
                print(f"loss: {losses[-1].value:,.1f}")

    if eval_rate >= 0.70:
        print("\nGATE: PASS (eval finish rate at or above 70 percent)")
    elif eval_rate < 0.50:
        print("\nGATE: FAIL (eval finish rate below 50 percent: stop with scripts/stop_real_run.ps1 and roll back)")
    else:
        print("\nGATE: WATCH (between 50 and 70 percent: keep watching)")


def main():
    args = parse_args()
    folder = find_run_folder(args.run)
    if folder is None:
        print("no tensorboard run folder found")
        return
    print(f"run folder: {folder}")
    accumulator = load_series(folder)
    tags = accumulator.Tags().get("scalars", [])

    if args.gate:
        print_gate(accumulator, args.gate_eval_points, args.gate_explo_points, args.min_step)
        return

    print("\n--- finish rate ---")
    for tag in sorted(tags):
        if "race_finished" in tag:
            print_series(accumulator, tag, args.tail)

    print("\n--- race time ---")
    for tag in sorted(tags):
        if ("race_time" in tag and "finished" not in tag and "ratio" not in tag and "robust" not in tag):
            print_series(accumulator, tag, args.tail)

    print("\n--- learning ---")
    for tag in sorted(tags):
        if any(key in tag for key in ("loss", "grad_norm", "td_error", "learning_rate", "memory_size", "gamma", "brake_duty")):
            if args.tag_filter and args.tag_filter not in tag:
                continue
            print_series(accumulator, tag, args.tail)

    print("\n--- frames ---")
    for tag in sorted(tags):
        if "cumul_number_frames_played" in tag:
            print_series(accumulator, tag, args.tail)


if __name__ == "__main__":
    main()
