"""Set or inspect the Training Mode enabled flag and 2h measurement window.

Called by train_mode_control.ps1, which is called by start_real_run.ps1 and
stop_real_run.ps1. Record-alert flags are deliberately left untouched: a record
is only announced once, even across restarts.

Usage: python scripts/train_mode_state.py [on|off|status]
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

STATE = Path(__file__).resolve().parents[1] / "train_mode" / "state.json"


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd not in ("on", "off", "status"):
        raise SystemExit(f"unknown command: {cmd}")
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"enabled": False}
    if cmd == "on":
        state.update({
            "enabled": True,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "mode": "TRAINING",
            "consecutive_degraded": 0,
            "last_degraded": None,
            "review_since": None,
            "last_check": None,
            "last_reason": [],
        })
    elif cmd == "off":
        state["enabled"] = False
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(json.dumps({k: state.get(k) for k in (
        "enabled", "mode", "started_at", "consecutive_degraded",
        "alerted_v2", "alerted_ghost",
    )}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
