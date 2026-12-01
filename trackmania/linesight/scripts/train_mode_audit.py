"""Training Mode audit for A13: diagnose where the agent makes mistakes.

Appends the problem statement (timeline + failure-location buckets + brake/stall
observations) to train_mode_audit.txt in the train_mode folder. Read-only.
"""
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.chdir(REPO)

MODE_DIR = REPO / "train_mode"
AUDIT_PATH = MODE_DIR / "audit.txt"
RUN_NAME = "a13_iqn_v5"
STALL_ZONE = 5820  # to 5860


def _load_state():
    return json.loads((MODE_DIR / "state.json").read_text(encoding="utf-8")) if (MODE_DIR / "state.json").exists() else {}


def main():
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    state = _load_state()
    t0 = datetime.fromisoformat(state.get("started_at", datetime.now(timezone.utc).isoformat())).timestamp()
    now = datetime.now(timezone.utc).timestamp()
    tb = REPO / "tensorboard"
    ev = {}
    for d in sorted(tb.glob(f"{RUN_NAME}*")):
        if not d.is_dir():
            continue
        ea = EventAccumulator(str(d), size_guidance={"scalars": 0})
        ea.Reload()
        for tag in ea.Tags().get("scalars", []):
            for e in ea.Scalars(tag):
                if e.wall_time >= t0:
                    ev.setdefault(tag, []).append(e)

    zones = sorted(ev.get("single_zone_reached_trained_A13", []), key=lambda e: e.step)
    finished = {e.step for e in ev.get("explo_race_finished_trained_A13", []) if e.value > 0.5}
    nonfin = [e.value for e in zones if e.step not in finished]

    def buckets():
        if not nonfin:
            return []
        maxv = max(nonfin)
        b = Counter()
        for v in nonfin:
            key = f"zone>={int(v // 100) * 100}"
            if v < 300:
                key = "zone<300"
            b[key] += 1
        out = [f"{k}:{n}({n / len(nonfin) * 100:.0f}%)" for k, n in sorted(b.items())]
        return out

    brake = ev.get("brake_duty_fly_window_A13", [])
    zone_map = {e.step: e.value for e in zones}
    brake_late = [e.value for e in brake if e.step in zone_map and zone_map[e.step] >= 5400 and e.wall_time >= t0]

    lines = []
    lines.append(f"AUDIT {datetime.fromtimestamp(now).strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"Mode start: {state.get('started_at', '?')}")
    lines.append(f"Non-finishing zone-marks: {len(nonfin)}")
    lines.append(f"Failure-location buckets: {' '.join(buckets()) or 'none'}")
    if nonfin:
        lines.append(f"Avg zone at failure: {sum(nonfin) / len(nonfin):.0f}, max zone: {max(nonfin):.0f}")
    if brake_late:
        lines.append(f"Brake duty, zones >=5400: mean={sum(brake_late) / len(brake_late):.3f}")
    lap = [e.value for e in ev.get("explo_race_time_finished_trained_A13", []) if e.value]
    if lap:
        lines.append(f"Lap series (ms): best={min(lap)} mean={sum(lap) / len(lap):.0f} n={len(lap)}")
    loss = ev.get("loss_test", [])
    if loss:
        lines.append(f"Last loss_test: {loss[-1].value:.2f}")
    text = "\n".join(lines)
    with AUDIT_PATH.open("a", encoding="utf-8") as f:
        f.write("\n\n" + text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
