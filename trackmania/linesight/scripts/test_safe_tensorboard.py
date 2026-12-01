"""Plain-assert regression test for the 2026-11-13 TensorBoard crash.

On 2026-11-13 at 03:02:49 the v5 learner died with a FileNotFoundError that
TensorBoard's worker thread had stored and re-raised from the next add_scalar.
These tests pin the contract of SafeSummaryWriter: a logging failure is
printed, swallowed and recovered from, and a broken directory is retried after
a cooldown instead of slowing the training loop down.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\test_safe_tensorboard.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trackmania_rl.safe_tensorboard import SafeSummaryWriter


class RecordingWriter:
    """Minimal stand-in that records calls and can fail on demand."""

    def __init__(self, fail_scalar_times=0, fail_close=False, fail_flush=False):
        self.fail_scalar_times = fail_scalar_times
        self.fail_close = fail_close
        self.fail_flush = fail_flush
        self.scalars = []
        self.texts = []
        self.layouts = []
        self.closed = False

    def add_scalar(self, *args, **kwargs):
        if self.fail_scalar_times > 0:
            self.fail_scalar_times -= 1
            raise FileNotFoundError(2, "No such file or directory")
        self.scalars.append((args, kwargs))

    def add_text(self, *args, **kwargs):
        self.texts.append((args, kwargs))

    def add_custom_scalars(self, *args, **kwargs):
        self.layouts.append((args, kwargs))

    def flush(self):
        if self.fail_flush:
            self.fail_flush = False
            raise FileNotFoundError(2, "No such file or directory")

    def close(self):
        self.closed = True
        if self.fail_close:
            raise OSError("close failed")


class Factory:
    """Hands out prepared writers, then creates blank ones, optionally failing."""

    def __init__(self, writers=None, fail_open_times=0):
        self.pending = list(writers or [])
        self.fail_open_times = fail_open_times
        self.created = 0
        self.writers = []

    def __call__(self, log_dir):
        if self.fail_open_times > 0:
            self.fail_open_times -= 1
            raise PermissionError(f"cannot open {log_dir}")
        if self.pending:
            writer = self.pending.pop(0)
        else:
            writer = RecordingWriter()
            self.created += 1
        self.writers.append(writer)
        return writer


def test_writes_reach_the_writer():
    writer = RecordingWriter()
    safe = SafeSummaryWriter("ignored", writer_factory=Factory([writer]))
    safe.add_scalar(tag="loss", scalar_value=1.5, global_step=7)
    safe.add_text("times_summary", "hello")
    assert writer.scalars == [((), {"tag": "loss", "scalar_value": 1.5, "global_step": 7})]
    assert writer.texts == [(("times_summary", "hello"), {})]
    assert safe.failures == 0


def test_a_failing_write_does_not_raise_and_switches_to_a_new_writer():
    first = RecordingWriter(fail_scalar_times=1)
    factory = Factory([first])
    safe = SafeSummaryWriter("ignored", writer_factory=factory)
    assert safe._writer is first
    safe.add_scalar(tag="loss", scalar_value=2.0)
    assert safe.failures == 1
    assert first.closed is True
    assert factory.created == 1
    assert safe._writer is not first
    safe.add_scalar(tag="loss", scalar_value=3.0)
    assert safe._writer.scalars == [((), {"tag": "loss", "scalar_value": 3.0})]


def test_a_failing_open_is_retried_only_after_the_cooldown():
    now = [0.0]
    factory = Factory(fail_open_times=2)
    safe = SafeSummaryWriter("ignored", writer_factory=factory, clock=lambda: now[0], retry_seconds=60.0)
    # Initial open failed, so the first write waits for the cooldown.
    safe.add_scalar(tag="loss", scalar_value=1.0)
    assert factory.fail_open_times == 1, "must not retry before the cooldown"
    now[0] = 61.0
    safe.add_scalar(tag="loss", scalar_value=2.0)  # retries the open, still fails (second failure)
    assert factory.fail_open_times == 0
    now[0] = 122.0
    safe.add_scalar(tag="loss", scalar_value=3.0)  # third attempt succeeds, this scalar lands
    assert factory.fail_open_times == 0
    assert factory.created == 1
    assert factory.writers[0].scalars == [((), {"tag": "loss", "scalar_value": 3.0})]


def test_a_failing_flush_does_not_raise_and_recovers():
    first = RecordingWriter(fail_flush=True)
    factory = Factory([first])
    safe = SafeSummaryWriter("ignored", writer_factory=factory)
    safe.flush()
    assert safe.failures == 1
    assert first.closed is True
    assert factory.created == 1
    safe.add_scalar(tag="loss", scalar_value=1.0)
    assert safe._writer.scalars == [((), {"tag": "loss", "scalar_value": 1.0})]


def test_close_never_raises_even_when_the_writer_close_fails():
    writer = RecordingWriter(fail_close=True)
    safe = SafeSummaryWriter("ignored", writer_factory=Factory([writer]))
    safe.close()
    assert writer.closed is True
    safe.close()  # second close is a no-op


def test_custom_scalars_are_forwarded():
    writer = RecordingWriter()
    safe = SafeSummaryWriter("ignored", writer_factory=Factory([writer]))
    safe.add_custom_scalars({"layout": {"loss": ["Multiline", ["loss"]]}})
    assert writer.layouts == [(({"layout": {"loss": ["Multiline", ["loss"]]}},), {})]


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
