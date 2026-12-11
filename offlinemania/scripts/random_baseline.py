"""20-episode random-action baseline for OfflineMania (proposal reference point).

Thin wrapper around scripts/eval_policy.py: one process per episode, N >= 2,
JSON result in output/eval/random_baseline.json with episode return and
average speed. This needs the Unity player, so it runs on a PC, not on the
JupyterLab training server.
"""

from __future__ import annotations

import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO_ROOT, "scripts", "eval_policy.py")
OUT = os.path.join(REPO_ROOT, "output", "eval", "random_baseline.json")


def main() -> int:
    cmd = [
        sys.executable,
        SCRIPT,
        "--episodes", "20",
        "--policy", "random",
        "--out", OUT,
    ]
    print("running:", " ".join(cmd))
    return subprocess.call(cmd, cwd=REPO_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
