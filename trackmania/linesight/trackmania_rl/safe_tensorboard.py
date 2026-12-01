"""TensorBoard writes that can never kill the learner.

Why this exists: on 2026-11-13 at 03:02:49 the v5 run was healthy at 862k
memories when TensorBoard's worker thread hit a transient FileNotFoundError on
its event file. The thread stored the exception, and the next add_scalar in
learner_process_fn re-raised it, which killed the learner process and left the
two frozen game windows behind.

TensorBoard's pure-Python GFile reopens the event file on every append
(compat/tensorflow_stub/io/gfile.py), so a single failed open during a run is
enough to lose all logging and, without this wrapper, the whole run. The
wrapper turns any logging failure into one printed warning, drops the broken
writer and opens a fresh event file in the same directory. If the directory
itself is broken, it keeps training and retries the open after a cooldown
instead of spinning on SummaryWriter creation for every scalar.
"""

from __future__ import annotations

import time
from pathlib import Path


def _default_writer_factory(log_dir):
    from torch.utils.tensorboard import SummaryWriter

    return SummaryWriter(log_dir=log_dir)


class SafeSummaryWriter:
    """A SummaryWriter stand-in whose failures are logged, never raised.

    Arguments:
        log_dir: directory that receives the event files.
        writer_factory: optional callable(log_dir) returning a writer. Tests
            use it to inject failing fakes; production uses torch's
            SummaryWriter.
        clock: monotonic clock, injectable for the retry cooldown test.
        retry_seconds: how long to wait before trying to reopen a writer after
            a failure, so a broken disk cannot slow the training loop down.
    """

    def __init__(self, log_dir, writer_factory=None, clock=time.monotonic, retry_seconds=60.0):
        self.log_dir = str(Path(log_dir))
        self._writer_factory = writer_factory or _default_writer_factory
        self._clock = clock
        self._retry_seconds = float(retry_seconds)
        self._writer = None
        self._retry_at = 0.0
        self._failures = 0
        try:
            self._writer = self._writer_factory(self.log_dir)
        except Exception as exc:
            self._writer = None
            self._retry_at = self._clock() + self._retry_seconds
            print(
                f"[tensorboard] could not open {self.log_dir}: {exc!r}; "
                f"training continues and retries in {self._retry_seconds:.0f} s",
                flush=True,
            )

    @property
    def failures(self):
        """Number of logging failures swallowed so far."""
        return self._failures

    def _reopen(self):
        try:
            self._writer = self._writer_factory(self.log_dir)
            self._retry_at = 0.0
            print(f"[tensorboard] opened a fresh event file in {self.log_dir}", flush=True)
            return True
        except Exception as exc:
            self._writer = None
            self._retry_at = self._clock() + self._retry_seconds
            print(
                f"[tensorboard] could not reopen {self.log_dir}: {exc!r}; "
                f"training continues and retries in {self._retry_seconds:.0f} s",
                flush=True,
            )
            return False

    def _write(self, method, *args, **kwargs):
        if self._writer is None:
            if self._clock() < self._retry_at:
                return
            if not self._reopen():
                return
        try:
            getattr(self._writer, method)(*args, **kwargs)
        except Exception as exc:
            self._failures += 1
            broken, self._writer = self._writer, None
            print(
                f"[tensorboard] {method} failed: {exc!r}; "
                "dropping the writer and starting a fresh event file",
                flush=True,
            )
            try:
                broken.close()
            except Exception:
                pass
            self._retry_at = self._clock() + self._retry_seconds
            self._reopen()

    def add_scalar(self, *args, **kwargs):
        self._write("add_scalar", *args, **kwargs)

    def add_text(self, *args, **kwargs):
        self._write("add_text", *args, **kwargs)

    def add_custom_scalars(self, *args, **kwargs):
        self._write("add_custom_scalars", *args, **kwargs)

    def flush(self):
        if self._writer is None:
            return
        try:
            self._writer.flush()
        except Exception as exc:
            self._failures += 1
            broken, self._writer = self._writer, None
            print(f"[tensorboard] flush failed: {exc!r}; dropping the writer", flush=True)
            try:
                broken.close()
            except Exception:
                pass
            self._retry_at = self._clock() + self._retry_seconds
            self._reopen()

    def close(self):
        """Best-effort close, safe to call from cleanup paths."""
        writer, self._writer = self._writer, None
        if writer is None:
            return
        try:
            writer.close()
        except Exception:
            pass
