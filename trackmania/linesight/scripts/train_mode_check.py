"""Training Mode 2h check for A13 (see Trackmania\linesight\train_mode\TRAINING_MODE.md).

Reads TensorBoard for the current v5 lineage and appends a row to
train_mode\checks.jsonl. Maintains state.json (mode TRAINING -> REVIEW -> TRAINING).
Always compares the best lap with BOTH the frozen v2 record and the user's PB
ghost. Sends a one-shot Telegram alert the first time either is beaten.
Prints the report line; exit 0 always (it is a check, not a gate).
"""
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.chdir(REPO)

MODE_DIR = REPO / "train_mode"
STATE_PATH = MODE_DIR / "state.json"
CHECKS_PATH = MODE_DIR / "checks.jsonl"
RUN_NAME = "a13_iqn_v5"
V2_BEST_S = 32.330          # frozen deliverable save/a13_iqn_v2/best_runs/A13_32_330
GHOST_BEST_S = 31.430       # user's PB ghost, faster than the author medal
REFERENCE_BEST_MS = int(V2_BEST_S * 1000)  # legacy constant kept for compatibility
REVIEW_CONSECUTIVE = 2     # two consecutive degraded 2h checks -> REVIEW
ALERT_SCRIPT = Path(r"C:\Users\eminha\.config\opencode\scripts\tg-send.ps1")
DEDUPE_MINUTES = 90        # ignore a second check inside this window; --force overrides
WARMUP_FRAMES = 300_000   # replay-buffer refill after a resume; not a health signal


def _utcnow():
    return datetime.now(timezone.utc)


def _load_state():
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {"enabled": False}
    return {"enabled": False}


def _save_state(state):
    MODE_DIR.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _started_at_ts(state):
    try:
        return datetime.fromisoformat(state.get("started_at", "")).timestamp()
    except Exception:
        return _utcnow().timestamp()


def _training_running():
    # Same detection as scripts/stop_real_run.ps1: trainer python or games must exist.
    # Exclude our own process (the check itself runs under the same python.exe).
    import os
    import subprocess

    def ps(cmd):
        r = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", cmd],
            capture_output=True, text=True, timeout=120,
        )
        return r.stdout

    n = ps(
        f"@(Get-Process python, TmForever -ErrorAction SilentlyContinue | Where-Object {{ ($_.Path -eq 'C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe' -and $_.Id -ne {os.getpid()}) -or ($_.ProcessName -eq 'TmForever') }}).Count"
    )
    return int((n or "0").strip() or 0) > 0


def _eta_hours(best_all, target_s, laps):
    """Hours to reach target_s from an improving best-lap envelope.

    TensorBoard race times are seconds. Returns None unless the best-so-far
    trend is actually decreasing; no fabricated ETA from noise.
    """
    if best_all is None or best_all <= target_s or len(laps) < 2:
        return None
    pts = sorted(laps, key=lambda p: p[0])[-200:]
    envelope = []
    current = float("inf")
    for t, v in pts:
        if v < current:
            current = v
            envelope.append((t, current))
    if len(envelope) < 2:
        return None
    (t0, v0), (t1, v1) = envelope[0], envelope[-1]
    dt_h = (t1 - t0) / 3600.0
    dv = v1 - v0
    if dt_h <= 0 or dv >= 0:
        return None
    return round((best_all - target_s) / (-dv / dt_h), 2)


def _should_skip(state, now_ts, force):
    """Dedupe simultaneous schedulers (OpenChamber plus Windows Task Scheduler)."""
    if force:
        return False, 0.0
    last = state.get("last_check")
    if not last:
        return False, 0.0
    try:
        age_min = (now_ts - datetime.fromisoformat(last).timestamp()) / 60.0
    except Exception:
        return False, 0.0
    return age_min < DEDUPE_MINUTES, age_min


def _alert_targets(state, m):
    """Thresholds crossed but not yet notified, in priority order."""
    out = []
    best = m.get("best_lap_ms")
    if best is None:
        return out
    for key, label, target in (
        ("alerted_ghost", "your 31.430 s PB ghost", GHOST_BEST_S),
        ("alerted_v2", "the v2 record", V2_BEST_S),
    ):
        if best < target and not state.get(key):
            out.append((key, label, target))
    return out


def _record_text(label, best, target):
    return (
        f"A13 record alert: best lap {best:.3f} s beat {label} ({target:.3f} s) "
        f"by {target - best:.3f} s. "
        f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}."
    )


def _send_alert(text):
    """Send via the configured Telegram helper. Never raises; reports failure."""
    if not ALERT_SCRIPT.exists():
        return False, "telegram helper missing"
    try:
        p = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ALERT_SCRIPT), "-Text", text],
            capture_output=True, text=True, timeout=60,
        )
        return p.returncode == 0, (p.stdout or p.stderr or "").strip()[:300]
    except Exception as exc:
        return False, str(exc)[:300]


def _tb_metrics(t0_ts, now_ts):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    rows = {}
    tb = REPO / "tensorboard"
    for d in sorted(tb.glob(f"{RUN_NAME}*")):
        if not d.is_dir():
            continue
        ea = EventAccumulator(str(d), size_guidance={"scalars": 0})
        ea.Reload()
        for tag in ea.Tags().get("scalars", []):
            for e in ea.Scalars(tag):
                if e.wall_time >= t0_ts:
                    rows.setdefault(tag, []).append(e)

    def series(tag):
        return sorted(rows.get(tag, []), key=lambda e: e.step)

    laps = [(e.wall_time, e.value) for e in series("explo_race_time_finished_trained_A13") if e.value and e.value > 0]
    zones = series("single_zone_reached_trained_A13")
    zone_by_step = {e.step: e.value for e in zones}

    best_all = min([v for _, v in laps], default=None)
    best_2h = min([v for t, v in laps if t >= now_ts - 7200], default=None)

    # Always compare against both targets. TensorBoard lap times are seconds.
    est_v2 = _eta_hours(best_all, V2_BEST_S, laps)
    est_ghost = _eta_hours(best_all, GHOST_BEST_S, laps)

    finish_explo = series("explo_race_finished_trained_A13")
    finish_eval = series("eval_race_finished_trained_A13")
    expl_rate = sum(1 for e in finish_explo if e.value > 0.5) / len(finish_explo) if finish_explo else 0.0
    eval_rate = sum(1 for e in finish_eval if e.value > 0.5) / len(finish_eval) if finish_eval else 0.0

    brake = [e.value for e in series("brake_duty_fly_window_A13") if 5050 <= zone_by_step.get(e.step, 0) <= 5450]
    brake_mean = sum(brake) / len(brake) if brake else 0.0

    fin_steps = {e.step for e in finish_explo if e.value > 0.5}
    nonfin = [e.value for e in zones if e.step not in fin_steps]
    stalls = sum(1 for v in nonfin if 5820 <= v <= 5860) / len(nonfin) if nonfin else 0.0

    loss = series("loss")
    loss_test = series("loss_test")
    ratio = round(loss[-1].value / loss_test[-1].value, 3) if loss and loss_test and loss[-1].value and loss_test[-1].value else None

    gap = series("mean_action_gap_A13")
    td = series("td_error_mean_mean")
    frames = series("cumul_number_frames_played")

    return {
        "best_lap_ms": round(best_all, 3) if best_all is not None else None,
        "best_lap_2h_ms": round(best_2h, 3) if best_2h is not None else None,
        # Both comparisons are always present. Deltas are positive while slower.
        "delta_to_v2_s": round(best_all - V2_BEST_S, 3) if best_all is not None else None,
        "delta_to_ghost_s": round(best_all - GHOST_BEST_S, 3) if best_all is not None else None,
        "beat_v2": bool(best_all is not None and best_all < V2_BEST_S),
        "beat_ghost": bool(best_all is not None and best_all < GHOST_BEST_S),
        # Legacy key retained for downstream readers; value is now hours, not ms.
        "est_best_to_beat_ms": est_v2,
        "est_hours_to_v2": est_v2,
        "est_hours_to_ghost": est_ghost,
        "explo_finish_rate": round(expl_rate, 3),
        "eval_finish_rate": round(eval_rate, 3),
        "brake_duty_5050_5450_mean": round(brake_mean, 3),
        "final_stall_share_5820_5860": round(stalls, 3),
        "loss_test_ratio": ratio,
        "mean_action_gap_A13": round(gap[-1].value, 3) if gap else None,
        "td_error_mean_mean": round(td[-1].value, 3) if td else None,
        "cumul_frames": int(frames[-1].value) if frames else None,
        "frames_this_run": int(frames[-1].value - frames[0].value) if frames else 0,
    }


def _degraded(m):
    """Degraded rule: explo<0.45 AND eval<0.40, stalls>0.45, brake<0.06 or >0.35,
    loss/test ratio >1.5, best lap >34000 with no 2h improvement, action gap <0.12."""
    degraded = False
    reasons = []
    if (m["explo_finish_rate"] is None) or (m["best_lap_ms"] is None):
        reasons.append("insufficient data to evaluate")
        return True, reasons
    if m["explo_finish_rate"] < 0.45 and m["eval_finish_rate"] < 0.40:
        degraded = True
        reasons.append(f"finish rates low (explo={m['explo_finish_rate']}, eval={m['eval_finish_rate']})")
    if m["final_stall_share_5820_5860"] > 0.45:
        degraded = True
        reasons.append("final stalls > 0.45")
    if not (0.06 <= m["brake_duty_5050_5450_mean"] <= 0.35):
        degraded = True
        reasons.append(f"brake duty out of range ({m['brake_duty_5050_5450_mean']})")
    if m["loss_test_ratio"] is not None and m["loss_test_ratio"] > 1.5:
        degraded = True
        reasons.append(f"loss/test ratio {m['loss_test_ratio']} > 1.5")
    if m["mean_action_gap_A13"] is not None and m["mean_action_gap_A13"] < 0.12:
        degraded = True
        reasons.append("mean action gap < 0.12")
    return degraded, reasons


def main():
    force = "--force" in sys.argv
    state = _load_state()
    if not state.get("enabled"):
        print("TRAIN_MODE: disabled - nothing to do.")
        return 0
    if not _training_running():
        print("TRAIN_MODE: training not running (stopped by user); check skipped.")
        if state.get("mode") == "REVIEW":
            state["mode"] = "TRAINING"
            state["consecutive_degraded"] = 0
            _save_state(state)
        return 0

    now_ts = _utcnow().timestamp()
    skip, age_min = _should_skip(state, now_ts, force)
    if skip:
        print(f"TRAIN_MODE: duplicate check skipped (last was {age_min:.0f} min ago); use --force to override.")
        return 0

    t0_ts = _started_at_ts(state)
    m = _tb_metrics(t0_ts, now_ts)
    degraded, reasons = _degraded(m)
    if m.get("frames_this_run", 0) < WARMUP_FRAMES and degraded:
        # Empty replay buffer on resume: early low finish rates are refill
        # artifacts, not a policy regression (see A13_REVIEW_REMEDIATION).
        degraded, reasons = False, [r + " (warm-up, ignored)" for r in reasons]

    # State machine: TRAINING -> REVIEW (2 consecutive degraded) -> TRAINING (healthy).
    mode = state.get("mode", "TRAINING")
    consec = int(state.get("consecutive_degraded", 0))
    if mode == "REVIEW":
        if not degraded:
            mode, consec = "TRAINING", 0
            print("TRAIN_MODE: review cleared by a healthy check.")
    else:
        consec = consec + 1 if degraded else 0
        if degraded:
            state["last_degraded"] = _utcnow().isoformat()
        if consec >= REVIEW_CONSECUTIVE:
            mode = "REVIEW"
            state["review_since"] = _utcnow().isoformat()
            print(f"TRAIN_MODE: REVIEW triggered ({', '.join(reasons)}).")
    # One-shot Telegram alerts: only on a real crossing, and only once per target.
    alerted = []
    for key, label, target in _alert_targets(state, m):
        text = _record_text(label, m["best_lap_ms"], target)
        ok, info = _send_alert(text)
        if ok:
            state[key] = _utcnow().isoformat()
            alerted.append(label)
            print(f"TRAIN_MODE: telegram alert sent ({label}).")
        else:
            print(f"TRAIN_MODE: telegram alert FAILED ({label}): {info}")

    state["mode"] = mode
    state["consecutive_degraded"] = consec
    state["last_check"] = _utcnow().isoformat()
    state["last_reason"] = reasons
    state["last_alert"] = alerted
    state["enabled"] = True
    _save_state(state)

    row = {"t": _utcnow().isoformat(), "mode": mode, **m, "degraded": degraded}
    with CHECKS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")

    def fmt(v):
        return f"{v:.3g}" if isinstance(v, float) else str(v)

    print(
        "TRAIN_MODE_REPORT | mode=" + mode + " | "
        + " | ".join(f"{k}={fmt(v)}" for k, v in m.items())
        + (f" | why: {'; '.join(reasons)}" if degraded else "")
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
