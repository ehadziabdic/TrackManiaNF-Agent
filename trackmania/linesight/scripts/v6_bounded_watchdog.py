"""Bounded watchdog for the v6 trial (v2 best weights on the v5 reference line).

Monitors every 15 min by forcing scripts/train_mode_check.py, which maintains
state.json, appends checks.jsonl and sends the one-shot Telegram on the first
lap below 32.330 s (v2 record) or 31.430 s (user PB ghost).

Terminal conditions:
  TARGET  - best lap < 31.430 s: stop training, hold the winning checkpoint.
  REVIEW  - 2 consecutive degraded checks after the warm-up grace: fail.
  TIMEOUT - 3 hours elapsed with no sub-32.330 s lap: fail.
  STOPPED - training stopped externally: end quietly.

On fail it stops training, snapshots the v6 save under a timestamped folder and
writes train_mode/v6_decision.json with status FAILED. It does NOT start any
replacement run; that is a separate, deliberate step (v5 from scratch on v5 line).

Usage: python scripts/v6_bounded_watchdog.py
"""
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = r"C:\Users\eminha\miniconda3\envs\linesight\python.exe"
MODE_DIR = REPO / "train_mode"
STATE = MODE_DIR / "state.json"
CHECKS = MODE_DIR / "checks.jsonl"
DECISION = MODE_DIR / "v6_decision.json"
CHECK_SCRIPT = REPO / "scripts" / "train_mode_check.py"
STOP_SCRIPT = REPO / "scripts" / "stop_real_run.ps1"
SAVE = REPO / "save"
V2 = 32.330
GHOST = 31.430
BUDGET_SEC = 3 * 3600
INTERVAL_SEC = 900
WARMUP_FRAMES = 300_000
PS = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass"]


def utcnow():
    return datetime.now(timezone.utc)


def write_decision(status, **kw):
    d = {"status": status, "updated_at": utcnow().isoformat(), **kw}
    DECISION.write_text(json.dumps(d, indent=2), encoding="utf-8")
    print("V6_WATCHDOG_DECISION " + json.dumps(d), flush=True)


def games_running():
    r = subprocess.run(
        PS + ["-Command", "@(Get-Process TmForever -ErrorAction SilentlyContinue).Count"],
        capture_output=True, text=True, timeout=60,
    )
    try:
        return int((r.stdout or "0").strip()) > 0
    except Exception:
        return False


def force_check():
    subprocess.run(
        [PY, str(CHECK_SCRIPT), "--force"], cwd=str(REPO),
        capture_output=True, text=True, timeout=300,
    )


def last_row():
    if not CHECKS.exists():
        return None
    rows = []
    for line in CHECKS.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            pass
    return rows[-1] if rows else None


def read_state():
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def stop_training():
    subprocess.run(PS + ["-File", str(STOP_SCRIPT)], cwd=str(REPO),
                   capture_output=True, text=True, timeout=180)


def snapshot(reason):
    src = SAVE / "a13_iqn_v6"
    if not src.exists():
        return None
    dst = SAVE / f"a13_iqn_v6_{utcnow().strftime('%Y%m%d_%H%M%S')}_{reason}"
    shutil.copytree(src, dst)
    return str(dst.relative_to(REPO))


def main():
    t0 = utcnow()
    write_decision("RUNNING", started_at=t0.isoformat(), budget_hours=3)
    while True:
        time.sleep(INTERVAL_SEC)
        if not games_running():
            write_decision("STOPPED_EXTERNAL", elapsed_min=round((utcnow() - t0).total_seconds() / 60, 1))
            return 0

        force_check()
        row = last_row() or {}
        state = read_state()
        best = row.get("best_lap_ms")
        mode = state.get("mode", "TRAINING")
        frames_this_run = int(row.get("frames_this_run", 0) or 0)
        elapsed = (utcnow() - t0).total_seconds()

        if best is not None and best < GHOST:
            stop_training()
            snap = snapshot("target_31_430")
            write_decision("TARGET_BEATEN", best_lap_s=best, snapshot=snap,
                           elapsed_min=round(elapsed / 60, 1))
            return 0

        if mode == "REVIEW" and frames_this_run >= WARMUP_FRAMES:
            stop_training()
            snap = snapshot("degraded_review")
            write_decision("FAILED_DEGRADED", best_lap_s=best, snapshot=snap,
                           reason=state.get("last_reason"), elapsed_min=round(elapsed / 60, 1))
            return 0

        if elapsed >= BUDGET_SEC:
            stop_training()
            snap = snapshot("timeout_3h")
            beat_v2 = bool(best is not None and best < V2)
            write_decision("FAILED_TIMEOUT" if not beat_v2 else "MILESTONE_V2_TIMEOUT",
                           best_lap_s=best, beat_v2=beat_v2, snapshot=snap,
                           elapsed_min=round(elapsed / 60, 1))
            return 0


if __name__ == "__main__":
    sys.exit(main())
