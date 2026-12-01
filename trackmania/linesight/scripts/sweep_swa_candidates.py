"""Evaluate every SWA candidate with identical seeds, using the isolated v2 config.

Read-only with respect to training and all checkpoints. Writes only telemetry
and log files under logs/. Prints a summary table. Optionally sends the
one-shot Telegram alert if any evaluated best lap beats 31.430 s.

Usage: python scripts/sweep_swa_candidates.py [--rollouts 20] [--alert]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = r"C:\Users\eminha\miniconda3\envs\linesight\python.exe"
CANDS = ROOT / "save" / "_swa_candidates"
TELEM = ROOT / "logs" / "telemetry"
LOGS = ROOT / "logs" / "swa_eval"
ALERT_SCRIPT = Path(r"C:\Users\eminha\.config\opencode\scripts\tg-send.ps1")
GHOST_S = 31.430
V2_S = 32.330

CANDIDATES = [
    "swa_record_window",
    "swa_ema_record",
    "swa_all_snapshots",
    "best_runs",
    "live_control",
]


def parse_results(path, log):
    """Lap times are printed by the driver (race_time=NNNms), not stored in
    the telemetry summary, so parse the driver log for finished rollouts."""
    import re

    laps = []
    n = 0
    if not log.exists():
        return 0, []
    pat = re.compile(
        r"rollout \d+: reason=(\S+) finished=(True|False) race_time=(\d+)ms"
    )
    for raw in log.open(encoding="utf-8", errors="ignore"):
        m = pat.search(raw)
        if not m:
            continue
        n += 1
        if m.group(2) == "True":
            t = int(m.group(3))
            if t > 0:
                laps.append(t / 1000.0)
    return n, laps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", type=int, default=20)
    ap.add_argument("--port", type=int, default=8480)
    ap.add_argument("--alert", action="store_true")
    args = ap.parse_args()
    TELEM.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    rows = []
    global_best = None
    global_best_name = None
    for i, name in enumerate(CANDIDATES):
        out = TELEM / f"swa_{name}.jsonl"
        log = LOGS / f"{name}.log"
        cmd = [
            PY, "-u", str(ROOT / "scripts" / "telemetry_driver.py"),
            "--config", "config_v2_eval",
            "--checkpoint", f"_swa_candidates/{name}",
            "--rollouts", str(args.rollouts),
            "--port", str(args.port),
            "--out", str(out),
            "--seed", str(1000 + i),
            "--line-starts-only",
        ]
        print(f"evaluating {name} ...", flush=True)
        with log.open("w", encoding="utf-8") as fh:
            r = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, timeout=3000)
        n, laps = parse_results(out, log)
        best = min(laps) if laps else None
        mean = sum(laps) / len(laps) if laps else None
        rows.append((name, n, len(laps), best, mean))
        if best is not None and (global_best is None or best < global_best):
            global_best, global_best_name = best, name
        print(f"  {name}: {len(laps)}/{n} finished, best={best}, mean={mean}", flush=True)

    print("\n=== SWA CANDIDATE SUMMARY ===")
    print(f"{'candidate':22} {'finished':>9} {'best_s':>8} {'mean_s':>8}")
    for name, n, nf, best, mean in rows:
        print(f"{name:22} {nf:>3}/{n:<5} {best if best else '-':>8} {round(mean,3) if mean else '-':>8}")
    print(f"\nglobal best: {global_best} s ({global_best_name})")

    if args.alert and global_best is not None and global_best < GHOST_S:
        text = (
            f"A13 record alert: evaluated best lap {global_best:.3f} s from {global_best_name} "
            f"beat your 31.430 s PB ghost by {GHOST_S - global_best:.3f} s."
        )
        if ALERT_SCRIPT.exists():
            p = subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ALERT_SCRIPT), "-Text", text],
                capture_output=True, text=True, timeout=60,
            )
            print(f"telegram sent={p.returncode == 0}: {text}")
        else:
            print("telegram helper missing")
    return 0


if __name__ == "__main__":
    sys.exit(main())
