"""Render the widget video of a saved best run: the agent's inputs and beliefs.

The video shows, for every frame of the lap, the twelve possible actions and
the advantage of each one (the height of the bar and its colour), which is the
agent's own view of why it pressed what it pressed. It is the most direct
picture of what the network learned.

Usage:
    python scripts/make_record_video.py --run A13_32_330 --out logs/video/A13_32_330.mp4
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from trackmania_rl import run_to_video  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=str, default="A13_32_330", help="the best_runs folder name")
    parser.add_argument("--save-dir", type=str, default="a13_iqn_v2")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--gap", type=float, default=0.5, help="the advantage gap that maps to full opacity")
    parser.add_argument("--limit", type=int, default=0, help="render only the first N frames (0 = all)")
    return parser.parse_args()


def main():
    args = parse_args()
    run_dir = ROOT / "save" / args.save_dir / "best_runs" / args.run
    q_values_path = run_dir / "q_values.joblib"
    if not q_values_path.exists():
        print(f"no q_values at {q_values_path}")
        return 1
    out_path = args.out or (ROOT / "logs" / "video" / f"{args.run}.mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    import joblib

    q_values = joblib.load(q_values_path)
    if args.limit:
        q_values = q_values[: args.limit]
    print(f"rendering {len(q_values)} frames into {out_path}")
    start = time.perf_counter()
    run_to_video.make_widget_video_from_q_values_on_disk(q_values_path, out_path, args.gap)
    print(f"done in {time.perf_counter() - start:.0f} s, size {out_path.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
