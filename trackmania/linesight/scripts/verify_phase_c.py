"""Verification matrix for Phase C (stability) on the live configuration.

Read-only: it runs the regression suites and inspects the live config and the
live code. It never writes to save/ and it never starts the game.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\verify_phase_c.py

Exit code 0 means every check passed.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config_files import config, config_copy  # noqa: E402
from trackmania_rl import utilities  # noqa: E402
from trackmania_rl.utilities import from_exponential_schedule  # noqa: E402

RESTORED_FRAMES = 12_943_947  # the frame counter of the restored 18:20 checkpoint

TEST_SUITES = [
    "scripts/test_finish_geometry.py",
    "scripts/test_reward_attribution.py",
    "scripts/test_brake_window_config.py",
    "scripts/test_launch_assist.py",
    "scripts/test_curriculum.py",
    "scripts/test_learner_stats.py",
    "scripts/test_gradient_telemetry.py",
    "scripts/test_policy_head_freeze.py",
    "scripts/test_snapshot_rotator.py",
]

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'} {name}" + (f" :: {detail}" if detail else ""), flush=True)
    return bool(ok)


def run_suite(script):
    proc = subprocess.run(
        [sys.executable, "-u", str(ROOT / script)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    tail = [line for line in proc.stdout.strip().splitlines() if line.strip()]
    summary = tail[-1] if tail else (proc.stderr.strip().splitlines() or ["no output"])[-1]
    return proc.returncode == 0, summary


def source(rel_path):
    return (ROOT / rel_path).read_text(encoding="utf-8", errors="replace")


print("=" * 78)
print("PHASE C VERIFICATION")
print("=" * 78)

print("\n-- regression suites --")
for suite in TEST_SUITES:
    ok, summary = run_suite(suite)
    check(f"suite {Path(suite).name}", ok, summary)

# ---------------------------------------------------------------- learning rate
lr_now = from_exponential_schedule(config_copy.lr_schedule, RESTORED_FRAMES)
lr_13_9 = from_exponential_schedule(config_copy.lr_schedule, 13_900_000)
lr_15_5 = from_exponential_schedule(config_copy.lr_schedule, 15_500_000)
lr_16 = from_exponential_schedule(config_copy.lr_schedule, 16_000_000)
check("C1 learning rate at the restored frame count is about 1.05e-6", abs(lr_now - 1.05e-6) < 0.1e-6, f"{lr_now:.3e}")
check("C1 learning rate is at least 5x below the old 1e-5", lr_now < 2e-6, f"{lr_now:.3e} vs 1e-5")
check("C1 learning rate ramps to 3e-6 at 13.9M frames", abs(lr_13_9 - 3e-6) < 1e-9, f"{lr_13_9:.3e}")
check("C1 learning rate reaches 5e-6 at 15.5M frames", abs(lr_15_5 - 5e-6) < 1e-9, f"{lr_15_5:.3e}")
check("C1 learning rate never goes back to 1e-5", lr_16 <= 5e-6, f"{lr_16:.3e}")

# ------------------------------------------------------------------- config keys
check("C2 gradient telemetry is on", config_copy.gradient_telemetry_enabled is True)
check("C3 policy head freeze is off for the first canary", config_copy.policy_head_freeze_batches == 0)
check("C4 snapshot interval is 900 s", config_copy.snapshot_interval_s == 900)
check("C4 snapshot keep count is 24", config_copy.snapshot_keep == 24)
for key in (
    "lr_schedule",
    "gradient_telemetry_enabled",
    "policy_head_freeze_batches",
    "snapshot_interval_s",
    "snapshot_keep",
):
    check(f"C master and live config agree on {key}", getattr(config, key) == getattr(config_copy, key))

# ------------------------------------------------------------------- code paths
check("C2 gradient_diagnostics exists", hasattr(utilities, "gradient_diagnostics"))
check("C3 PolicyHeadFreeze exists", hasattr(utilities, "PolicyHeadFreeze"))
iqn_source = source("trackmania_rl/agents/iqn.py")
check("C2 the trainer computes the diagnostics", "utilities.gradient_diagnostics(" in iqn_source)
check("C2 the trainer keeps the last diagnostics", "self.last_diagnostics = diagnostics" in iqn_source)
check("C3 the trainer applies the policy head freeze", "self.policy_head_freeze.apply(" in iqn_source)
check("C3 the trainer exposes the freeze arming", "def set_policy_head_freeze" in iqn_source)
learner_source = source("trackmania_rl/multiprocess/learner_process.py")
check("C2 the learner collects the diagnostics", "gradient_diagnostics_history.append" in learner_source)
check("C2 the learner writes them to tensorboard", "gradient_diagnostics_batches" in learner_source)
check("C3 the learner arms the freeze from the config", "trainer.set_policy_head_freeze(" in learner_source)
check("C4 the snapshot rotator exists", (ROOT / "scripts" / "snapshot_rotator.py").exists())
launcher = source("scripts/start_real_run.ps1")
check("C4 the launcher starts the snapshot rotator", "snapshot_rotator.py" in launcher)
check("C4 the stop script kills the rotator", "Get-Process python" in source("scripts/stop_real_run.ps1"))

# ----------------------------------------------------------------- untouched levers
check("C5 gamma is still 1.0 at the restored frame count", from_exponential_schedule(config_copy.gamma_schedule, RESTORED_FRAMES) == 1.0)
check("C5 the gradient clip values are untouched", config_copy.clip_grad_norm == 30 and config_copy.clip_grad_value == 1000)
check("C5 the buffer warm-up is untouched", config_copy.memory_size_schedule[-1] == (7_000_000 * config_copy.global_schedule_speed, (200_000, 150_000)))
check("C5 the live line is still ext5", "A13-Race_0.5m_cl_ext5.npy" in source("config_files/config.py"))

# ---------------------------------------------------------------------- summary
print("\n" + "=" * 78)
failed = [name for name, ok, _ in results if not ok]
print(f"{len(results) - len(failed)} checks passed, {len(failed)} failed")
if failed:
    print("failed checks:")
    for name in failed:
        print(f"  - {name}")
print("=" * 78)
sys.exit(1 if failed else 0)
