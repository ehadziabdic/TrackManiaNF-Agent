"""Sample many greedy line-start laps from a chosen checkpoint and alert once
if any lap beats the user's 31.430 s PB ghost. Evaluation only: never trains
or writes a checkpoint.

Usage: python scripts/hunt_fast_lap.py --checkpoint _swa_candidates/best_runs --rollouts 200
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = r"C:\Users\eminha\miniconda3\envs\linesight\python.exe"
LOGS = ROOT / "logs" / "swa_eval"
TELEM = ROOT / "logs" / "telemetry"
ALERT = Path(r"C:\Users\eminha\.config\opencode\scripts\tg-send.ps1")
GHOST = 31.430
V2 = 32.330


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_v2_eval", help="config_files module to evaluate with")
    ap.add_argument("--checkpoint", default="_swa_candidates/best_runs")
    ap.add_argument("--rollouts", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--port", type=int, default=8480)
    ap.add_argument("--alert", action="store_true")
    args = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    TELEM.mkdir(parents=True, exist_ok=True)

    tag = args.checkpoint.replace("/", "_").replace("\\", "_")
    out = TELEM / f"hunt_{tag}_{args.rollouts}.jsonl"
    log = LOGS / f"hunt_{tag}_{args.rollouts}.log"
    cmd = [
        PY, "-u", str(ROOT / "scripts" / "telemetry_driver.py"),
        "--config", args.config,
        "--checkpoint", args.checkpoint,
        "--rollouts", str(args.rollouts),
        "--port", str(args.port),
        "--out", str(out),
        "--seed", str(args.seed),
        "--line-starts-only",
    ]
    print(f"sampling {args.rollouts} laps from {args.checkpoint}", flush=True)
    with log.open("w", encoding="utf-8") as fh:
        r = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, timeout=5400)

    pat = re.compile(r"rollout \d+: reason=(\S+) finished=(True|False) race_time=(\d+)ms")
    laps = []
    n = 0
    for raw in log.open(encoding="utf-8", errors="ignore"):
        m = pat.search(raw)
        if not m:
            continue
        n += 1
        if m.group(2) == "True":
            t = int(m.group(3))
            if t > 0:
                laps.append(t / 1000.0)
    laps.sort()
    print(f"finished {len(laps)}/{n}")
    if laps:
        print(f"best={laps[0]:.3f}s  p10={laps[len(laps)//10]:.3f}s  median={laps[len(laps)//2]:.3f}s")
        print("fastest 10:", [round(x, 3) for x in laps[:10]])
    best = laps[0] if laps else None
    if args.alert and best is not None and best < GHOST:
        text = (
            f"A13 record alert: greedy lap {best:.3f} s from {args.checkpoint} "
            f"beat your 31.430 s PB ghost by {GHOST - best:.3f} s."
        )
        if ALERT.exists():
            p = subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ALERT), "-Text", text],
                capture_output=True, text=True, timeout=60,
            )
            print(f"telegram sent={p.returncode == 0}: {text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
