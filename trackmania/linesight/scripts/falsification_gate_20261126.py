"""Evaluate the 2026-11-26 endstall falsification continuation.

Run:  python scripts/falsification_gate_20261126.py

Reads ONLY TensorBoard events written after the continuation baseline marker,
so it measures this resumed segment and not the prior run. Read-only: it never
changes state.json, stops training, or edits configs.

Pre-registered gate (from docs/A13_REVIEW_REMEDIATION_20261126_1800.md):
  frames >= 10,500,000
  explo finish rate >= 0.45
  final-sector stall share <= 0.25
  best lap < 34.17 s
PASS on all four means the 8.5M-9.9M dip was a normal phase and the erosion
verdict is falsified. FAIL means hold the known-good deliverable checkpoint.
"""

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BASELINE = ROOT / "train_mode" / "falsification_baseline_20261126.json"
HEALTHY_HASH = "05E4C65B8FAA360EA816465D4F0F095423C843ED339FDFFDB77FD89FFCB5C0CB"
TARGET_FRAMES = 10_500_000


def _sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def main():
    b = json.loads(BASELINE.read_text(encoding="utf-8"))
    t0 = float(b["wall_time"])
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    rows = {}
    tb = ROOT / "tensorboard"
    for d in sorted(tb.glob("a13_iqn_v5*")):
        if not d.is_dir() or "backup" in d.name:
            continue
        ea = EventAccumulator(str(d), size_guidance={"scalars": 0})
        ea.Reload()
        for tag in ea.Tags().get("scalars", []):
            for e in ea.Scalars(tag):
                if e.wall_time > t0:
                    rows.setdefault(tag, []).append(e)

    def series(tag):
        return sorted(rows.get(tag, []), key=lambda e: e.step)

    laps = [e.value for e in series("explo_race_time_finished_trained_A13") if e.value and e.value > 0]
    finish_explo = series("explo_race_finished_trained_A13")
    finish_eval = series("eval_race_finished_trained_A13")
    zones = series("single_zone_reached_trained_A13")
    zone_by_step = {e.step: e.value for e in zones}

    explo = sum(1 for e in finish_explo if e.value > 0.5) / len(finish_explo) if finish_explo else None
    evalr = sum(1 for e in finish_eval if e.value > 0.5) / len(finish_eval) if finish_eval else None
    fin_steps = {e.step for e in finish_explo if e.value > 0.5}
    nonfin = [e.value for e in zones if e.step not in fin_steps]
    stalls = sum(1 for v in nonfin if 5820 <= v <= 5860) / len(nonfin) if nonfin else None
    brake = [e.value for e in series("brake_duty_fly_window_A13")
             if 5050 <= zone_by_step.get(e.step, 0) <= 5450]
    brake_mean = sum(brake) / len(brake) if brake else None
    frames_s = series("cumul_number_frames_played")
    frames = int(frames_s[-1].value) if frames_s else b["frames"]
    gap = series("mean_action_gap_A13")
    td = series("td_error_mean_mean")
    best = min(laps) if laps else None

    cfg_ok = all(_sha(ROOT / "config_files" / name) == HEALTHY_HASH
                 for name in ("config.py", "config_copy.py", "config_v5_finetune.py"))

    checks = {
        "frames": (frames >= TARGET_FRAMES, f"{frames} >= {TARGET_FRAMES}"),
        "explo_finish_rate": (explo is not None and explo >= 0.45, explo),
        "final_stall_share": (stalls is not None and stalls <= 0.25, stalls),
        "best_lap_s": (best is not None and best < 34.17, best),
        "config_hash_intact": (cfg_ok, cfg_ok),
    }
    ready = frames >= TARGET_FRAMES
    status = "PENDING" if not ready else ("PASS" if all(v[0] for v in checks.values()) else "FAIL")

    print("FALSIFICATION_GATE | " + " | ".join(
        f"{k}={v[1] if not isinstance(v[1], float) else round(v[1], 3)}({'ok' if v[0] else 'no'})"
        for k, v in checks.items()
    ))
    print(f"eval_finish_rate={round(evalr, 3) if evalr is not None else None} "
          f"brake_duty={round(brake_mean, 3) if brake_mean is not None else None} "
          f"action_gap={round(gap[-1].value, 3) if gap else None} "
          f"td_error={round(td[-1].value, 3) if td else None} "
          f"new_events={sum(len(v) for v in rows.values())}")
    print(f"STATUS={status} | checked_at={datetime.now(timezone.utc).isoformat()} "
          f"| baseline_wall_time={t0}")
    if status == "PASS":
        print("VERDICT: erosion hypothesis falsified; dip was a normal phase.")
    elif status == "FAIL":
        print("VERDICT: erosion confirmed; restore and hold the 19 Nov deliverable checkpoint.")
    else:
        print(f"VERDICT: waiting for {TARGET_FRAMES:,} frames before judging.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
