"""Plain-assert tests for the Phase C gradient diagnostics.

Why this exists: on 2026-11-11 the policy collapsed while the loss curve only
showed a plateau. The learner logged the gradient norm but not what the
clipping did to it, so it was impossible to tell whether the update was
dominated by a few coordinates or was simply too large for the value target
that Phase A had just changed. These tests pin the numbers the diagnostics
have to report.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\test_gradient_telemetry.py
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trackmania_rl.utilities import gradient_diagnostics


def test_total_norm_is_the_l2_norm_of_every_coordinate():
    grads = [("a", torch.tensor([3.0, 4.0])), ("b", torch.tensor([0.0]))]
    diag = gradient_diagnostics(grads, clip_grad_norm=30.0, clip_grad_value=1000.0)
    assert abs(diag["grad_norm_total"] - 5.0) < 1e-6, diag


def test_head_norms_are_separated():
    grads = [
        ("A_head.0.weight", torch.tensor([3.0, 4.0])),
        ("V_head.0.weight", torch.tensor([12.0])),
        ("features.0.weight", torch.tensor([5.0])),
    ]
    diag = gradient_diagnostics(grads, clip_grad_norm=30.0, clip_grad_value=1000.0)
    assert abs(diag["grad_norm_A_head"] - 5.0) < 1e-6, diag
    assert abs(diag["grad_norm_V_head"] - 12.0) < 1e-6, diag
    assert abs(diag["grad_norm_other"] - 5.0) < 1e-6, diag


def test_value_clip_hit_fraction_counts_coordinates_at_or_above_the_clip():
    grads = [("a", torch.tensor([1000.0, 1500.0, 10.0]))]
    diag = gradient_diagnostics(grads, clip_grad_norm=1e9, clip_grad_value=1000.0)
    # 1000.0 is exactly at the clip, 1500.0 is above it, 10.0 is not.
    assert abs(diag["grad_value_clip_hit_fraction"] - 2.0 / 3.0) < 1e-9, diag


def test_value_clip_hit_fraction_is_zero_when_nothing_reaches_the_clip():
    grads = [("a", torch.tensor([1.0, 2.0]))]
    diag = gradient_diagnostics(grads, clip_grad_norm=30.0, clip_grad_value=1000.0)
    assert diag["grad_value_clip_hit_fraction"] == 0.0, diag


def test_norm_clip_scale_is_the_factor_the_clip_would_apply():
    grads = [("a", torch.tensor([30.0, 40.0]))]  # norm 50
    diag = gradient_diagnostics(grads, clip_grad_norm=30.0, clip_grad_value=1000.0)
    assert abs(diag["grad_norm_clip_scale"] - 0.6) < 1e-9, diag


def test_norm_clip_scale_is_one_when_the_norm_is_below_the_clip():
    grads = [("a", torch.tensor([1.0, 2.0]))]  # norm 2.2
    diag = gradient_diagnostics(grads, clip_grad_norm=30.0, clip_grad_value=1000.0)
    assert abs(diag["grad_norm_clip_scale"] - 1.0) < 1e-9, diag


def test_no_gradients_is_not_a_crash():
    diag = gradient_diagnostics([], clip_grad_norm=30.0, clip_grad_value=1000.0)
    assert diag["grad_norm_total"] == 0.0, diag
    assert diag["grad_norm_clip_scale"] == 1.0, diag
    assert diag["grad_value_clip_hit_fraction"] == 0.0, diag
    assert diag["grad_norm_A_head"] == 0.0, diag


def test_none_gradients_are_skipped():
    grads = [("a", None), ("b", torch.tensor([3.0, 4.0]))]
    diag = gradient_diagnostics(grads, clip_grad_norm=30.0, clip_grad_value=1000.0)
    assert abs(diag["grad_norm_total"] - 5.0) < 1e-6, diag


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
