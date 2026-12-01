"""Red-green gate for the v2 SWA candidate builder.

Before the builder/candidates exist this fails; after they are built it passes.
It checks that every candidate state dict is finite, loadable by the live
network, and that the record-window SWA is exactly the element-wise mean of
its five source snapshots.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CANDS = ROOT / "save" / "_swa_candidates"
RECORD_SNAPSHOTS = [
    "20261112_041306",
    "20261112_044342",
    "20261112_045842",
    "20261112_051342",
    "20261112_052842",
]
SOURCE = ROOT / "save" / "_snapshots" / "a13_iqn_v2"


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def test_builder_module_present():
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_swa_candidates  # noqa: F401

    assert callable(build_swa_candidates.average_state_dicts)


def test_record_window_swa_is_exact_mean():
    target = CANDS / "swa_record_window" / "weights1.torch"
    assert target.exists(), "run scripts/build_swa_candidates.py first"
    got = _load(target)
    parts = [_load(SOURCE / s / "weights1.torch") for s in RECORD_SNAPSHOTS]
    expected = {}
    for k in parts[0]:
        expected[k] = torch.stack([p[k].float() for p in parts]).mean(0)
    assert set(got) == set(expected)
    for k in expected:
        assert np.allclose(got[k].float().numpy(), expected[k].numpy(), atol=1e-6), k


def test_all_candidates_finite_and_shaped():
    ref = _load(ROOT / "save" / "a13_iqn_v2" / "weights1.torch")
    dirs = sorted(p for p in CANDS.iterdir() if p.is_dir()) if CANDS.exists() else []
    assert len(dirs) >= 3, "expected at least three SWA candidates"
    for d in dirs:
        for name in ("weights1.torch", "weights2.torch"):
            p = d / name
            assert p.exists(), f"{d.name} missing {name}"
            sd = _load(p)
            assert set(sd) == set(ref), f"{d.name}/{name} key mismatch"
            for k, v in sd.items():
                assert torch.isfinite(v).all(), f"{d.name}/{name}/{k} not finite"
                assert tuple(v.shape) == tuple(ref[k].shape), f"{d.name}/{name}/{k} shape"


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:
                failures += 1
                print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"swa test: {3 - failures} passed, {failures} failed")
    sys.exit(1 if failures else 0)
