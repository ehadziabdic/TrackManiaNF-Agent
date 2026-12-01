"""Human-readable progress report for the a13_iqn_v5 run.

The run is the fresh from-scratch lineage on the normal A13 route (finish at
loaded zone 5,872, 2,931.8 m), not the WR shortcut. It reads the training log
for curriculum progress and the TensorBoard scalars for the finish rate and lap
time, compares with the previous report stored in logs/v5_check_state.json, and
prints a short report. The state records its run name, so a state left by
another lineage is ignored.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\v5_progress_report.py
"""

import argparse
import json
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs"
TB_BASE = ROOT / "tensorboard"
RUN_NAME = "a13_iqn_v5"
STATE = LOG_DIR / "v5_check_state.json"
# The distance from the start to the finish arch of the line the run trains on
# (loaded zone 5872 of A13-Race_0.5m_cl_ext5.npy and of the v5 line built on
# its zone numbering). The WR line was 2163.9 m, this route is 767.9 m
# longer, so the WR-era thresholds and milestones do not apply here.
TRACK_M = 2931.8
TIMEOUT_S = 119.0


def newest_tb_dir():
    """The TensorBoard folder of the current run stage.

    The learner appends a suffix (`_2`, `_3`, ...) when the frame count crosses
    a schedule step, so the run writes to several folders over its life. The
    newest one is where the fresh scalars are.
    """
    folders = [
        p
        for p in TB_BASE.glob(RUN_NAME + "*")
        if p.is_dir() and list(p.glob("events.out.tfevents*"))
    ]
    if not folders:
        return None
    return max(
        folders,
        key=lambda p: max(f.stat().st_mtime for f in p.glob("events.out.tfevents*")),
    )


def newest_train_log():
    logs = sorted(LOG_DIR.glob("train_*.log"), key=lambda p: p.stat().st_mtime)
    return logs[-1] if logs else None


def parse_log(path):
    nmg = None
    first_nmg = None
    batches = 0
    max_m = None
    last_curriculum = None
    for line in path.read_text(errors="replace").splitlines():
        match = re.match(r" NMG=(\d+)", line)
        if match:
            nmg = int(match.group(1))
            if first_nmg is None:
                first_nmg = nmg
        if line.startswith("B "):
            batches += 1
        match = re.match(r"curriculum: (\d+) states, ([\d.]+) m to ([\d.]+) m", line)
        if match:
            last_curriculum = line.strip()
            value = float(match.group(3))
            max_m = value if max_m is None else max(max_m, value)
    return nmg, first_nmg, batches, max_m, last_curriculum


def load_tensorboard(since_wall):
    tb_dir = newest_tb_dir()
    if tb_dir is None:
        return None
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        return None
    accumulator = EventAccumulator(str(tb_dir), size_guidance={"scalars": 0})
    accumulator.Reload()
    tags = set(accumulator.Tags().get("scalars", []))
    result = {}
    for key, tag in (
        ("finish", "explo_race_finished_trained_A13"),
        ("time", "explo_race_time_trained_A13"),
        ("zone", "single_zone_reached_trained_A13"),
    ):
        result[key] = ([event for event in accumulator.Scalars(tag) if event.wall_time >= since_wall] if tag in tags else [])
    result["zone_all"] = list(accumulator.Scalars("single_zone_reached_trained_A13")) if "single_zone_reached_trained_A13" in tags else []
    return result


def games_running():
    try:
        text = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq TmForever.exe"],
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout.lower()
        return text.count("tmforever.exe")
    except Exception:
        return -1


def gpu_summary():
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout.strip()
    except Exception:
        return "unknown"


def pct(value):
    return f"{value * 100:.1f}%"


def zone_to_m(zone):
    """Convert a track zone index to metres the same way the curriculum summary does."""
    return max(0.0, (zone - 20) * 0.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="ignore the previous report and start a new baseline")
    parser.add_argument("--no-save", action="store_true", help="do not update the report state")
    args = parser.parse_args()

    now = time.time()
    log = newest_train_log()
    if log is None:
        print("no training log found")
        return 1
    err = Path(str(log).replace(".log", ".err.log"))

    nmg, first_nmg, batches, max_m, last_curriculum = parse_log(log)
    previous = None
    if STATE.exists() and not args.reset:
        try:
            previous = json.loads(STATE.read_text())
        except Exception:
            previous = None
    # The state file outlived the old v5 lineage (the WR-line run that is now
    # a13_iqn_wr). A comparison against that run would be meaningless, so a
    # state written for another run name is ignored.
    if previous is not None and previous.get("run_name") != RUN_NAME:
        previous = None

    since = previous["checked_at"] if previous else now - 1800
    tb = load_tensorboard(since)
    finish_events = tb["finish"] if tb else []
    time_events = tb["time"] if tb else []
    zone_events = tb["zone"] if tb else []
    zone_all = tb["zone_all"] if tb else []
    reach_window = zone_to_m(max((event.value for event in zone_events), default=0)) if zone_events else None
    reach_best = zone_to_m(max((event.value for event in zone_all), default=0)) if zone_all else None
    attempts = len(finish_events)
    finishes = sum(1 for event in finish_events if event.value >= 0.5)
    finish_rate = finishes / attempts if attempts else None
    lap_times = [event.value for event in time_events if event.value < TIMEOUT_S]
    best_lap = min(lap_times) if lap_times else None

    log_age_min = (now - log.stat().st_mtime) / 60
    traceback_count = 0
    if err.exists():
        traceback_count = len(re.findall(r"Traceback|RuntimeError|gather", err.read_text(errors="replace")))
    games = games_running()
    checkpoint = ROOT / "save" / "a13_iqn_v5" / "weights1.torch"
    checkpoint_time = datetime.fromtimestamp(checkpoint.stat().st_mtime).strftime("%H:%M") if checkpoint.exists() else "missing"

    finish_m = TRACK_M - 20
    if traceback_count or log_age_min > 10 or games == 0:
        problems = []
        if traceback_count:
            problems.append(f"{traceback_count} traceback lines")
        if log_age_min > 10:
            problems.append(f"log silent {log_age_min:.0f} min")
        if games == 0:
            problems.append("no game window")
        verdict = "NEEDS ATTENTION: " + ", ".join(problems)
    # The curriculum prints metres, so the gate thresholds are metres too. The
    # v5 line is the normal A13 route: 2,931.8 m from the start to the finish
    # arch at loaded zone 5,872, with the final-straight gates from zone 5,450
    # (2,725 m) and the takeoff seeds from zone 4,850 (2,425 m).
    elif max_m is not None and max_m >= finish_m:
        verdict = "healthy, the finish has been reached"
    elif max_m is not None and max_m >= 0.95 * TRACK_M:
        verdict = "healthy, reached the final straight"
    elif max_m is not None and max_m >= 0.75 * TRACK_M:
        verdict = "healthy, reached the last quarter"
    elif max_m is not None and max_m >= 0.5 * TRACK_M:
        verdict = "healthy, past halfway"
    elif max_m is not None and max_m >= 0.25 * TRACK_M:
        verdict = "healthy, reached the first quarter"
    else:
        verdict = "healthy, still learning the opening section"

    lines = [f"A13 v5 report, {datetime.now().strftime('%H:%M')}"]
    lines.append(f"Verdict: {verdict}")

    if attempts:
        lap_word = "lap" if finishes == 1 else "laps"
        if best_lap is not None:
            lines.append(f"Laps: {finishes} finished {lap_word} of {attempts} attempts ({pct(finish_rate)}). Best lap: {best_lap:.2f} s.")
        else:
            lines.append(f"Laps: {finishes} finished {lap_word} of {attempts} attempts ({pct(finish_rate)}). Best lap: none yet.")
    else:
        lines.append("Laps: no new rollout results in this window (TensorBoard may lag a few minutes).")

    if reach_window is not None:
        if reach_best is not None and reach_best > reach_window + 0.5:
            lines.append(
                f"Car: drove up to {reach_window:.0f} m of {TRACK_M:.0f} m in this window "
                f"({pct(reach_window / TRACK_M)} of the track), best ever {reach_best:.0f} m."
            )
        elif reach_best is not None:
            lines.append(
                f"Car: drove up to {reach_window:.0f} m of {TRACK_M:.0f} m in this window "
                f"({pct(reach_window / TRACK_M)} of the track), which is the best so far."
            )

    if max_m is not None:
        share = max_m / TRACK_M
        if previous and previous.get("max_m") is not None:
            delta = max_m - previous["max_m"]
            if previous["max_m"] > 0:
                relative = f", {delta / previous['max_m'] * 100:+.1f}% vs the previous report"
            else:
                relative = ""
            lines.append(
                f"Ladder: practice starting points captured up to {max_m:.0f} m of {TRACK_M:.0f} m ({pct(share)}). "
                f"Previous: {previous['max_m']:.0f} m ({delta:+.0f} m{relative})."
            )
        else:
            lines.append(f"Ladder: practice starting points captured up to {max_m:.0f} m of {TRACK_M:.0f} m ({pct(share)}). Baseline recorded.")

    if previous and previous.get("nmg") is not None and nmg is not None:
        minutes = max((now - previous["checked_at"]) / 60, 1)
        new_memories = nmg - previous["nmg"]
        rate = new_memories / minutes
        previous_rate = previous.get("nmg_per_min")
        if previous_rate:
            change = (rate - previous_rate) / previous_rate * 100
            comparison = f", {change:+.1f}% vs the previous window"
        else:
            comparison = ""
        lines.append(f"Learning: {new_memories:,} new memories at {rate:,.0f} per minute{comparison}.")
    elif nmg is not None and first_nmg is not None:
        minutes = max((now - log.stat().st_ctime) / 60, 1)
        rate = (nmg - first_nmg) / minutes
        lines.append(f"Learning: {nmg - first_nmg:,} new memories at {rate:,.0f} per minute. Baseline recorded.")
    else:
        rate = None

    lines.append(
        f"Health: checkpoint {checkpoint_time}, games {games}/2, log updated {max(0.0, log_age_min):.0f} min ago, "
        f"GPU {gpu_summary()}, crash {'yes' if traceback_count else 'no'}."
    )
    print("\n".join(lines))

    if not args.no_save:
        state = {
            "run_name": RUN_NAME,
            "checked_at": now,
            "nmg": nmg,
            "nmg_per_min": rate,
            "batches": batches,
            "max_m": max_m,
            "reach_m": reach_best,
            "reach_window_m": reach_window,
            "finish_rate": finish_rate,
            "best_lap": best_lap,
            "finishes": finishes,
            "attempts": attempts,
        }
        STATE.write_text(json.dumps(state, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
