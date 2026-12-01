"""Build SWA / EMA weight-averaged candidates from the winning v2 trajectory.

Read-only with respect to the frozen v2 lineage and the v5 deliverable: it only
writes new folders under save/_swa_candidates/. Evaluation is done separately
with scripts/telemetry_driver.py --checkpoint <candidate>.

Usage: python scripts/build_swa_candidates.py
"""
import shutil
import sys
from collections import OrderedDict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "save" / "_snapshots" / "a13_iqn_v2"
OUT = ROOT / "save" / "_swa_candidates"
BASE = ROOT / "save" / "a13_iqn_v2"

RECORD = [
    "20261112_041306",
    "20261112_044342",
    "20261112_045842",
    "20261112_051342",
    "20261112_052842",
]
ALL = [
    "20261112_022704",
    "20261112_024214",
    "20261112_025714",
    "20261112_031214",
    "20261112_035806",
    "20261112_041306",
    "20261112_044342",
    "20261112_045842",
    "20261112_051342",
    "20261112_052842",
    "20261112_054342",
]
AUX = ("optimizer1.torch", "scaler.torch", "accumulated_stats.joblib")


def _load(p):
    return torch.load(p, map_location="cpu", weights_only=False)


def average_state_dicts(state_dicts, weights=None):
    """Element-wise weighted mean of float32 state dicts, keyed identically."""
    if not state_dicts:
        raise ValueError("no state dicts to average")
    w = weights if weights is not None else [1.0] * len(state_dicts)
    if len(w) != len(state_dicts):
        raise ValueError("weights length mismatch")
    total = float(sum(w))
    w = [x / total for x in w]
    keys = set(state_dicts[0])
    for sd in state_dicts:
        if set(sd) != keys:
            raise ValueError("state dict key mismatch")
    out = OrderedDict()
    for k in state_dicts[0]:
        acc = state_dicts[0][k].float() * w[0]
        for sd, wi in zip(state_dicts[1:], w[1:]):
            acc = acc + sd[k].float() * wi
        out[k] = acc.contiguous()
    return out


def _snap(names):
    return [_load(SNAP / n / "weights1.torch") for n in names]


def _write(name, state):
    d = OUT / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    torch.save(state, d / "weights1.torch")
    torch.save(state, d / "weights2.torch")
    for f in AUX:
        src = BASE / f
        if src.exists():
            shutil.copyfile(src, d / f)
    print(f"built {name}: {d}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _write("swa_record_window", average_state_dicts(_snap(RECORD)))
    _write("swa_all_snapshots", average_state_dicts(_snap(ALL)))
    # EMA-style emphasis on the three snapshots at/after the 32.330 s record.
    _write("swa_ema_record", average_state_dicts(_snap(RECORD), weights=[1, 1, 2, 3, 4]))
    # Control candidates: verbatim record-moment and final weights.
    for name, src in (
        ("best_runs", BASE / "best_runs" / "weights1.torch"),
        ("live_control", BASE / "weights1.torch"),
    ):
        _write(name, _load(src))
    return 0


if __name__ == "__main__":
    sys.exit(main())
