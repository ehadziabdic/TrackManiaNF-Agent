"""Plain-assert tests for the trainer guard in prepare_next_lineage.py.

The guard must look at the linesight environment's python only: this machine
always runs other python processes (the Telegram bot, scraping helpers), and a
plain "any python.exe" check made the script refuse to prepare a lineage while
nothing was training.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\test_prepare_guard.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import prepare_next_lineage as pnl


class StubCompleted:
    def __init__(self, stdout):
        self.stdout = stdout


def call_guard(monkeypatch_stdout):
    original = pnl.subprocess.run

    def fake_run(args, **kwargs):
        assert "powershell" in args[0], args
        assert "linesight" in args[-1], args
        return StubCompleted(monkeypatch_stdout)

    pnl.subprocess.run = fake_run
    try:
        return pnl.trainer_is_running()
    finally:
        pnl.subprocess.run = original


def test_no_linesight_python_means_no_trainer():
    assert call_guard("") is False
    assert call_guard("   \n") is False


def test_the_script_ignores_itself_and_its_parent():
    import os

    assert call_guard(f"{os.getpid()}\n") is False
    assert call_guard(f"{os.getpid()}\n{os.getppid()}\n") is False
    assert call_guard(f"{os.getpid()}\n4321\n") is True


def test_a_linesight_python_means_a_trainer():
    assert call_guard("4321\n") is True


def test_the_guard_asks_for_the_linesight_executable():
    assert "linesight" in pnl.TRAINER_PYTHON_GLOB


if __name__ == "__main__":
    failures = 0
    tests = [name for name in globals() if name.startswith("test_") and callable(globals()[name])]
    for name in sorted(tests):
        try:
            globals()[name]()
            print(f"PASS {name}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL {name}: {exc}")
    print(f"\n{len(tests) - failures} passed, {failures} failed")
    sys.exit(1 if failures else 0)
