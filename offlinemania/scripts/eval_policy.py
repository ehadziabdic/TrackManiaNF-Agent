"""N-episode evaluation harness for OfflineMania.

Why one process per episode
---------------------------
`OfflineMania.offlineManiaWrapper.UnityEnv` owns a Unity player process
(`UnityEnvironment._process`). A player serves exactly one episode, so a fresh
player means a fresh process. This harness therefore runs every episode in its
own child process and talks to that child over a result file.

Because the wrapper ignores seeds (`reset(seed=...)` drops the seed and
`UnityEnv.__init__` never forwards its seed to Unity), every episode starts
from a randomized car position. There is no single-episode number here: the
harness reports N episodes with mean and sample standard deviation.

Usage
-----
    python scripts/eval_policy.py --episodes 20 --policy random --out output/eval/random_baseline.json

Exit codes
----------
    0  every requested episode completed; in --leak-policy strict mode also no leaks/unknowns
    1  at least one episode failed or timed out, or (strict) a leak/unknown was detected
        (the result JSON is still written)
    2  bad usage (for example N < 2)
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (REPO_ROOT, os.path.join(REPO_ROOT, "Game")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEFAULT_GAME_FILE = os.path.join(REPO_ROOT, "Game", "Windows", "OfflineMania.exe")
DEFAULT_TIME_SCALE = 20.0
# measured episode wall time is ~10-13s at time_scale 20; 120s is ~10x headroom,
# and a hung player costs at most 120s rather than 300s
DEFAULT_EPISODE_TIMEOUT = 120.0
MIN_EPISODES = 2


# --------------------------------------------------------------------------- #
# policies
# --------------------------------------------------------------------------- #
class RandomPolicy:
    """Uniform random actions inside the declared action space Box(-1, 1, (2,))."""

    name = "random"

    def __init__(self, seed=None):
        self.seed = seed

    def reset(self, env):
        # the environment itself ignores seeds; this seeds only the action space
        self._space = env.action_space
        if self.seed is not None:
            self._space.seed(self.seed)

    def act(self, env, state=None):
        # the space is Box(-1, 1), so samples respect the declared action range
        # (deployment contract: clip to the declared space, always)
        return self._space.sample()


class TorchPolicy:
    """Policy trained by scripts/train_offline.py (policy.pt checkpoint).

    Actions are clipped to [-1, 1] at deployment, per the proposal. The model
    runs on CPU inside the episode worker; torch is imported lazily so the
    random baseline never needs it.
    """

    name = "torch"

    def __init__(self, seed=None, policy_file=None):
        self.seed = seed
        self.policy_file = policy_file
        self._model = None
        self._method = None

    def reset(self, env):
        if self._model is not None:
            return
        if not self.policy_file or not os.path.exists(self.policy_file):
            raise SystemExit(f"--policy-file not found: {self.policy_file}")
        import torch

        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from offline_algos import GaussianPolicy, mlp

        ckpt = torch.load(self.policy_file, map_location="cpu", weights_only=False)
        obs_dim = int(ckpt.get("obs_dim", 33))
        act_dim = int(ckpt.get("act_dim", 2))
        hidden = tuple(ckpt.get("hidden_sizes", (256, 256)))
        self._method = ckpt.get("method", "bc")
        if self._method == "bc":
            self._model = mlp([obs_dim, *hidden, act_dim])
        else:
            self._model = GaussianPolicy(obs_dim, act_dim, hidden)
        self._model.load_state_dict(ckpt["state_dict"])
        self._model.eval()

    def act(self, env, state=None):
        import torch

        obs = torch.as_tensor(state, dtype=torch.float32).reshape(1, -1)
        with torch.no_grad():
            if self._method == "bc":
                action = self._model(obs).cpu().numpy()
            else:
                action, _, _ = self._model.sample(obs, deterministic=True)
                action = action.cpu().numpy()
        return np.clip(action.reshape(-1), -1.0, 1.0).astype("float32")


POLICY_FACTORIES = {"random": RandomPolicy, "torch": TorchPolicy}


def build_policy(name, seed=None, policy_file=None):
    if name not in POLICY_FACTORIES:
        raise SystemExit(
            f"unknown policy {name!r}; available: {sorted(POLICY_FACTORIES)} "
            "(trained policies run with --policy torch --policy-file output/.../policy.pt)"
        )
    if name == "torch":
        return TorchPolicy(seed=seed, policy_file=policy_file)
    return POLICY_FACTORIES[name](seed=seed)


# --------------------------------------------------------------------------- #
# player process helpers
# --------------------------------------------------------------------------- #
def pid_alive(pid):
    """True if the pid is alive, False if it is gone, None if we cannot tell."""
    if pid is None:
        return False
    if os.name == "nt":
        try:
            out = subprocess.run(
                ["tasklist", "/FI", f"PID eq {int(pid)}", "/NH"], capture_output=True, text=True, timeout=30
            ).stdout
        except Exception:
            return None
        return str(int(pid)) in out
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except Exception:
        return None


def wait_for_player_exit(pid, timeout=10.0, interval=0.5):
    """Poll until the player is gone or `timeout` elapses.

    Returns 'dead' | 'alive' | 'unknown'. A player that refuses to die is a
    leak; 'unknown' means the check itself failed, which is not proof of a
    clean run either.
    """
    if pid is None:
        return "dead"
    deadline = time.time() + timeout
    unknown_seen = False
    while time.time() < deadline:
        state = pid_alive(pid)
        if state is False:
            return "dead"
        if state is None:
            unknown_seen = True
            time.sleep(interval)
            continue
        time.sleep(interval)
    if unknown_seen and pid_alive(pid) is None:
        return "unknown"
    return "alive"


def kill_tree(pid):
    """Kill a child process and everything it started (the Unity player)."""
    if pid is None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(int(pid))],
                capture_output=True,
                text=True,
                timeout=60,
            )
        else:
            import signal

            os.killpg(os.getpgid(int(pid)), signal.SIGKILL)
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# worker: one episode in this process
# --------------------------------------------------------------------------- #
def worker_main(args):
    result = {
        "ok": False,
        "return": None,
        "mean_speed": None,
        "steps": 0,
        "wall_time_s": None,
        "player_pid": None,
        "terminated": None,
        "truncated": None,
        "error": None,
        "traceback": None,
    }
    t0 = time.time()
    env = None
    try:
        import gymnasium as gym

        import OfflineMania  # noqa: F401  registers 'OfflineMania-v0'

        policy = build_policy(args.policy, seed=args.seed, policy_file=getattr(args, "policy_file", None))
        env = gym.make(
            "OfflineMania-v0",
            game_files=args.game_file,
            no_graphics=True,
            time_scale=args.time_scale,
        )
        unity_env = getattr(env.unwrapped, "unity_env", None)
        proc = getattr(unity_env, "_process", None)
        if proc is not None:
            result["player_pid"] = proc.pid

        state, info = env.reset()
        if not isinstance(info, dict):
            raise RuntimeError(f"reset() info is {type(info)}, expected dict")

        policy.reset(env)

        total = 0.0
        steps = 0
        speed_sum = 0.0
        while True:
            action = policy.act(env, state)
            state, reward, terminated, truncated, info = env.step(action)
            total += float(reward)
            # Average speed (proposal metric): velocity is the last 3 of the
            # 33-float observation (15 raycasts = 30 floats, then XYZ velocity).
            speed_sum += float(np.linalg.norm(np.asarray(state, dtype=np.float64)[-3:]))
            steps += 1
            if bool(terminated) or bool(truncated):
                result["terminated"] = bool(terminated)
                result["truncated"] = bool(truncated)
                break

        result["ok"] = True
        result["return"] = total
        result["mean_speed"] = speed_sum / steps if steps else None
        result["steps"] = steps
    except BaseException as exc:  # noqa: BLE001 - the worker must never hang
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        result["wall_time_s"] = time.time() - t0
        result["player_alive_after_close"] = pid_alive(result["player_pid"])

    if args.result_file:
        with open(args.result_file, "w", encoding="utf-8") as fh:
            json.dump(result, fh)
    print(json.dumps(result))
    return 0 if result["ok"] else 1


# --------------------------------------------------------------------------- #
# parent: run N episodes, one child process each
# --------------------------------------------------------------------------- #
def run_episode(episode_index, args):
    tmpdir = tempfile.mkdtemp(prefix=f"om_ep{episode_index:03d}_")
    result_file = os.path.join(tmpdir, "episode.json")
    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "--_worker",
        "--result-file",
        result_file,
        "--game-file",
        args.game_file,
        "--time-scale",
        str(args.time_scale),
        "--policy",
        args.policy,
    ]
    if args.seed is not None:
        cmd += ["--seed", str(args.seed + episode_index)]
    if getattr(args, "policy_file", None):
        cmd += ["--policy-file", os.path.abspath(args.policy_file)]

    t0 = time.time()
    proc = subprocess.Popen(
        cmd,
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        # POSIX: own session so the timeout handler can killpg without
        # signalling this harness's own process group
        start_new_session=(os.name != "nt"),
    )
    stdout, stderr = "", ""
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=args.episode_timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        kill_tree(proc.pid)
        try:
            stdout, stderr = proc.communicate(timeout=30)
        except Exception:
            pass

    record = {
        "index": episode_index,
        "status": "ok",
        "return": None,
        "mean_speed": None,
        "steps": 0,
        "wall_time_s": time.time() - t0,
        "player_pid": None,
        "player_alive_after": None,
        "exit_code": proc.returncode,
        "error": None,
        "traceback": None,
    }

    if timed_out:
        record["status"] = "timeout"
        record["error"] = f"episode exceeded the {args.episode_timeout:.0f}s hard timeout; process tree killed"
    elif os.path.exists(result_file):
        try:
            with open(result_file, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except Exception as exc:
            record["status"] = "failed"
            record["error"] = f"could not read the episode result file: {exc}"
            payload = None
        if payload is not None:
            record["return"] = payload.get("return")
            record["mean_speed"] = payload.get("mean_speed")
            record["steps"] = payload.get("steps")
            record["player_pid"] = payload.get("player_pid")
            record["player_alive_after"] = payload.get("player_alive_after_close")
            record["wall_time_s"] = payload.get("wall_time_s", record["wall_time_s"])
            if not payload.get("ok"):
                record["status"] = "failed"
                record["error"] = payload.get("error")
                record["traceback"] = payload.get("traceback")
    else:
        record["status"] = "failed"
        record["error"] = "the worker produced no result file"
        if stderr:
            record["traceback"] = stderr[-4000:]

    if stderr and record["status"] != "ok":
        record["stderr_tail"] = stderr[-2000:]

    # leak check: wait for this episode's player to exit (up to 10s).
    # 'alive' means the player survived the episode: a leak.
    # 'unknown' means the check itself could not run; it is not proof of clean.
    if record.get("player_pid"):
        leak_state = wait_for_player_exit(record["player_pid"], timeout=10.0)
    else:
        leak_state = "unknown"
    record["player_leak_state"] = leak_state
    record["player_leaked"] = leak_state == "alive"
    if leak_state == "alive" and record["status"] == "ok":
        record["status"] = "ok_with_player_leak"

    try:
        os.remove(result_file)
        os.rmdir(tmpdir)
    except Exception:
        pass
    return record


def aggregate(records):
    ok_returns = [r["return"] for r in records if r["status"] == "ok" and r["return"] is not None]
    leak_returns = [r["return"] for r in records if r["status"] == "ok_with_player_leak" and r["return"] is not None]
    returns = ok_returns + leak_returns
    speeds = [
        r["mean_speed"]
        for r in records
        if r["status"] in ("ok", "ok_with_player_leak") and r.get("mean_speed") is not None
    ]
    out = {
        "n_ok": len(ok_returns),
        "n_ok_with_leak": len(leak_returns),
        "n_failed": len(records) - len(returns),
        "returns": returns,
        "mean": None,
        "sd": None,
        "min": None,
        "max": None,
        "mean_speed_mean": None,
        "mean_speed_sd": None,
    }
    if returns:
        import statistics

        out["mean"] = statistics.fmean(returns)
        out["sd"] = statistics.stdev(returns) if len(returns) > 1 else 0.0
        out["min"] = min(returns)
        out["max"] = max(returns)
    if speeds:
        import statistics

        out["mean_speed_mean"] = statistics.fmean(speeds)
        out["mean_speed_sd"] = statistics.stdev(speeds) if len(speeds) > 1 else 0.0
    return out


def parent_main(args):
    if args.episodes < MIN_EPISODES:
        print(
            f"ERROR: --episodes must be at least {MIN_EPISODES}: the environment ignores seeds, "
            "so a single episode cannot give a standard deviation.",
            file=sys.stderr,
        )
        return 2
    if not os.path.exists(args.game_file):
        print(f"ERROR: game file not found: {args.game_file}", file=sys.stderr)
        return 2

    t0 = time.time()
    records = []
    for i in range(args.episodes):
        rec = run_episode(i, args)
        records.append(rec)
        status = rec["status"]
        ret = rec["return"]
        ret_txt = f"{ret:.3f}" if isinstance(ret, (int, float)) else "n/a"
        print(
            f"[{i + 1}/{args.episodes}] {status:20s} return={ret_txt:>12s} "
            f"steps={rec['steps']:>5d} wall={rec['wall_time_s']:6.1f}s",
            flush=True,
        )

    agg = aggregate(records)
    leaks = sum(1 for r in records if r.get("player_leaked"))
    unknowns = sum(1 for r in records if r.get("player_leak_state") == "unknown")
    result = {
        "schema_version": 1,
        "policy": args.policy,
        "game_file": os.path.abspath(args.game_file),
        "time_scale": args.time_scale,
        "episode_timeout_s": args.episode_timeout,
        "N": args.episodes,
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "wall_time_s": time.time() - t0,
        "player_process_leaks": leaks,
        "player_leak_checks_unknown": unknowns,
        "leak_policy": args.leak_policy,
        **agg,
        "episodes": records,
    }

    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
        print(f"wrote {args.out}")

    print(
        f"policy={args.policy} N={args.episodes} n_ok={agg['n_ok']} n_ok_with_leak={agg['n_ok_with_leak']} "
        f"n_failed={agg['n_failed']} mean={agg['mean']} sd={agg['sd']} min={agg['min']} max={agg['max']} "
        f"wall_time_s={result['wall_time_s']:.1f} player_leaks={leaks} leak_checks_unknown={unknowns}"
    )
    if args.leak_policy == "strict":
        return 0 if (agg["n_failed"] == 0 and leaks == 0 and unknowns == 0) else 1
    return 0 if agg["n_failed"] == 0 else 1


def build_parser():
    p = argparse.ArgumentParser(description="Evaluate a policy on OfflineMania over N episodes.")
    p.add_argument("--episodes", type=int, default=20, help="number of episodes (minimum 2)")
    p.add_argument("--policy", type=str, default="random", help="policy name: random or torch")
    p.add_argument("--policy-file", type=str, default=None, help="policy.pt checkpoint for --policy torch")
    p.add_argument("--out", type=str, default=None, help="path of the JSON result file")
    p.add_argument("--game-file", type=str, default=DEFAULT_GAME_FILE, help="path to the Unity player")
    p.add_argument("--time-scale", type=float, default=DEFAULT_TIME_SCALE, help="Unity time scale")
    p.add_argument(
        "--episode-timeout",
        type=float,
        default=DEFAULT_EPISODE_TIMEOUT,
        help="hard per-episode timeout in seconds; the player is killed when it trips",
    )
    p.add_argument("--seed", type=int, default=None, help="seed for the action-space RNG only (the env ignores seeds)")
    p.add_argument(
        "--leak-policy",
        choices=["warn", "strict"],
        default="warn",
        help="strict: exit 1 if any player leaked or any leak check came back unknown",
    )
    p.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--result-file", type=str, default=None, help=argparse.SUPPRESS)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args._worker:
        return worker_main(args)
    return parent_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
