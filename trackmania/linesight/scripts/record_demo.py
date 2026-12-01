"""Record the agent driving the map in the real game.

This is the end to end demonstration for the write-up: the agent's recorded
inputs are replayed through TMInterface into TrackMania itself, the game runs
windowed on the desktop, and the desktop is recorded so there is a video of it.

Usage:
    python scripts/record_demo.py --replay save/a13_iqn_v2/best_runs/A13_32_330/A13_32_330.inputs --out logs/video/demo.mp4
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = r"C:\Users\eminha\miniconda3\envs\linesight\python.exe"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", type=str, required=True, help="the .inputs file to drive the lap with")
    parser.add_argument("--out", type=Path, default=ROOT / "logs" / "video" / "demo.mp4")
    parser.add_argument("--port", type=int, default=8480)
    parser.add_argument("--seconds", type=int, default=75, help="how long to record")
    parser.add_argument("--no-video", action="store_true", help="drive the lap without recording")
    return parser.parse_args()


def main():
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    telemetry = ROOT / "logs" / "telemetry" / "demo_run.jsonl"

    recorder = None
    if not args.no_video:
        # gdigrab captures the desktop, which is where the windowed game is.
        recorder = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-f",
                "gdigrab",
                "-framerate",
                "30",
                "-i",
                "desktop",
                "-t",
                str(args.seconds),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                str(args.out),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print(f"recording the desktop for {args.seconds} s into {args.out}")

    driver = subprocess.Popen(
        [
            PYTHON,
            "-u",
            str(ROOT / "scripts" / "telemetry_driver.py"),
            "--replay",
            args.replay,
            "--rollouts",
            "1",
            "--port",
            str(args.port),
            "--out",
            str(telemetry),
            "--line-starts-only",
        ],
        cwd=str(ROOT),
    )
    try:
        driver.wait()
    except KeyboardInterrupt:
        driver.terminate()
    if recorder is not None:
        recorder.wait()
        if args.out.exists():
            print(f"video written: {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
        else:
            print("the recording failed, check that ffmpeg has the gdigrab input")


if __name__ == "__main__":
    main()
