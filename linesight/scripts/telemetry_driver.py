"""
Greedy-eval telemetry runner for the A13-Race run.

Runs N greedy (no exploration) rollouts on the current checkpoint, recording per-action
telemetry to a JSONL file. Read-only with respect to training: it only loads
weights1.torch from the save directory and never writes the checkpoint.

Usage:
  python scripts/telemetry_driver.py --rollouts 300 --port 8478 --out logs/telemetry/eval_run.jsonl
  python scripts/telemetry_driver.py --replay save/a13_iqn_v2/best_runs/A13_32_820/A13_32_820.inputs --port 8478 --rollouts 1 --out logs/telemetry/replay_a13_32820.jsonl
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

root = Path(__file__).resolve().parents[1]
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

from config_files import config_copy  # noqa: E402

from trackmania_rl.agents import iqn  # noqa: E402
from trackmania_rl.map_loader import load_next_map_zone_centers  # noqa: E402
from trackmania_rl.tmi_interaction import game_instance_manager  # noqa: E402
from trackmania_rl.utilities import set_random_seed  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollouts", type=int, default=10)
    parser.add_argument("--port", type=int, default=8478)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay", type=Path, default=None, help=".inputs file to replay instead of the policy")
    parser.add_argument("--line-starts-only", action="store_true", help="force curriculum to always start from the line start")
    parser.add_argument("--line", type=str, default=None, help="zone-centers .npy override inside maps/ (diagnostic)")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def greedy_from_weights(save_dir):
    inference_network, _ = iqn.make_untrained_iqn_network(False, is_inference=True)
    state = torch.load(save_dir / "weights1.torch", map_location="cuda", weights_only=False)
    inference_network.load_state_dict(state)
    inference_network.eval()
    inferer = iqn.Inferer(inference_network, config_copy.iqn_k, config_copy.tau_epsilon_boltzmann)
    inferer.is_explo = False
    inferer.epsilon = 0.0
    inferer.epsilon_boltzmann = 0.0
    return inferer.get_exploration_action


class ReplayPolicy:
    """Callable matching exploration_policy using a .inputs timeline."""

    def __init__(self, path):
        self.events = []
        for raw in open(path, encoding="utf-8"):
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            interval = parts[0]
            button = parts[-1].replace(".", "")
            a, b = interval.split("-")
            self.events.append((float(a), float(b), button))
        self.n_calls = 0
        # Build (accel, brake, left, right) -> action_idx mapping
        self.flag_to_action = {}
        for idx, inp in enumerate(config_copy.inputs):
            key = (inp["accelerate"], inp["brake"], inp["left"], inp["right"])
            self.flag_to_action[key] = idx

    def held(self, t, button):
        return any(a - 1e-9 <= t < b - 1e-9 and btn == button for a, b, btn in self.events)

    def __call__(self, frame, floats):
        t = self.n_calls * 0.05
        up = self.held(t, "up")
        down = self.held(t, "down")
        left = self.held(t, "left")
        right = self.held(t, "right")
        self.n_calls += 1
        action = self.flag_to_action.get((up, down, left, right), 0)
        q_values = np.zeros(len(config_copy.inputs), dtype=np.float32)
        return action, True, 0.0, q_values


def main():
    args = parse_args()
    set_random_seed(args.seed)
    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    map_tuple = next(iter(config_copy.map_cycle))
    # map_cycle is a list of iterators; grabe the first A13 tuple
    for it in config_copy.map_cycle:
        try:
            tuple_of_maps = next(it)
        except StopIteration:
            continue
        if "A13" in str(tuple_of_maps[0]):
            map_tuple = tuple_of_maps
            break
    map_name, map_path, zone_centers_filename = map_tuple[0], map_tuple[1], map_tuple[2]
    if args.line:
        zone_centers_filename = args.line
    print(f"eval driver: map {map_name} path {map_path} line {zone_centers_filename}")

    zone_centers = load_next_map_zone_centers(zone_centers_filename, root)
    save_dir = root / "save" / config_copy.run_name
    print(f"checkpoint: {save_dir}")

    if args.replay is not None:
        policy = ReplayPolicy(args.replay)
        print(f"replay policy from {args.replay}")
    else:
        policy = greedy_from_weights(save_dir)
        print("greedy policy from weights1.torch")

    game_spawning_lock = __import__("multiprocessing").Lock()
    tmi = game_instance_manager.GameInstanceManager(
        game_spawning_lock=game_spawning_lock,
        running_speed=config_copy.running_speed,
        run_steps_per_action=config_copy.tm_engine_step_per_action,
        max_overall_duration_ms=config_copy.cutoff_rollout_if_race_not_finished_within_duration_ms,
        max_minirace_duration_ms=config_copy.cutoff_rollout_if_no_vcp_passed_within_duration_ms,
        tmi_port=args.port,
        shared_connected=None,
    )
    tmi.telemetry_path = str(out_path)
    if getattr(args, "line_starts_only", False):
        # Force every eval rollout to start from the start line, so the stats
        # correspond to a clean lap rather than a curriculum-assisted one.
        tmi.curriculum.start_line_fraction = 1.0
        tmi.curriculum.frontier_fraction = 0.0
        print("telemetry: line-starts-only mode")
    print(f"telemetry out: {out_path}")

    update_counter = {"n": 0}

    def update_network():
        update_counter["n"] += 1

    results = []
    for i in range(args.rollouts):
        t0 = time.perf_counter()
        try:
            rollout_results, end_race_stats = tmi.rollout(
                exploration_policy=policy,
                map_path=map_path,
                zone_centers=zone_centers,
                update_network=update_network,
            )
        except Exception as e:
            print(f"rollout {i} crashed: {type(e).__name__}: {e}")
            time.sleep(2)
            try:
                if tmi.iface is not None:
                    tmi.iface.close()
            except Exception:
                pass
            tmi.iface = None
            tmi.msgtype_response_to_wakeup_TMI = None
            tmi.timeout_has_been_set = False
            continue
        stats = end_race_stats or {}
        results.append(
            {
                "rollout": i,
                "duration_s": round(time.perf_counter() - t0, 2),
                "end_reason": stats.get("end_reason"),
                "finished": bool(stats.get("race_finished", False)),
                "race_time_ms": stats.get("race_time"),
                "furthest_zone_idx": rollout_results.get("furthest_zone_idx") if rollout_results else None,
            }
        )
        print(
            f"rollout {i}: reason={results[-1]['end_reason']} finished={results[-1]['finished']} "
            f"race_time={results[-1]['race_time_ms']}ms "
            f"wall_clock={results[-1]['duration_s']}s furthest_zone={results[-1]['furthest_zone_idx']}",
            flush=True,
        )

    n_fin = sum(1 for r in results if r["finished"])
    print(f"done: {n_fin}/{len(results)} finished")
    if tmi.is_game_running():
        tmi.close_game()


if __name__ == "__main__":
    main()
