"""Plain-assert tests for the Phase C policy head freeze.

Why this exists: the collapse of 2026-11-11 happened in the first batches
after the value target changed (Phase A moved the finish zone and fixed the
action attribution). The lever that was not tried yet is to let the value
head adapt to the new target before the policy is allowed to move. The
advantage head is frozen for that warm-up.

Note this is a partial freeze: the shared trunk still receives the gradient of
the value loss, so the policy can still drift indirectly. That is why it is
off by default and only armed when a canary shows the policy moving too fast.

Run with:
    C:\\Users\\eminha\\miniconda3\\envs\\linesight\\python.exe scripts\\test_policy_head_freeze.py
"""

import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trackmania_rl.utilities import PolicyHeadFreeze


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Linear(4, 4)
        self.A_head = nn.Linear(4, 3)
        self.V_head = nn.Linear(4, 1)

    def forward(self, x):
        h = self.features(x)
        return self.V_head(h) + self.A_head(h)


def _net_with_grads():
    net = TinyNet()
    loss = net(torch.ones(2, 4)).sum()
    loss.backward()
    return net


def test_freeze_drops_the_advantage_head_gradient_only():
    net = _net_with_grads()
    freeze = PolicyHeadFreeze()
    freeze.arm(1)
    dropped = freeze.apply(net.named_parameters())
    assert dropped == 2, dropped  # A_head.weight and A_head.bias
    assert net.A_head.weight.grad is None
    assert net.A_head.bias.grad is None
    assert net.V_head.weight.grad is not None
    assert net.features.weight.grad is not None


def test_freeze_expires_after_the_armed_number_of_batches():
    net = _net_with_grads()
    freeze = PolicyHeadFreeze()
    freeze.arm(2)
    freeze.apply(net.named_parameters())
    net.zero_grad(set_to_none=True)
    loss = net(torch.ones(2, 4)).sum()
    loss.backward()
    dropped = freeze.apply(net.named_parameters())
    assert dropped == 2, dropped
    net.zero_grad(set_to_none=True)
    loss = net(torch.ones(2, 4)).sum()
    loss.backward()
    assert freeze.apply(net.named_parameters()) == 0
    assert net.A_head.weight.grad is not None


def test_freeze_is_off_until_armed():
    net = _net_with_grads()
    freeze = PolicyHeadFreeze()
    assert freeze.apply(net.named_parameters()) == 0
    assert net.A_head.weight.grad is not None


def test_arming_zero_or_negative_is_still_off():
    net = _net_with_grads()
    freeze = PolicyHeadFreeze()
    freeze.arm(0)
    assert freeze.apply(net.named_parameters()) == 0
    freeze.arm(-5)
    assert freeze.apply(net.named_parameters()) == 0
    assert net.A_head.weight.grad is not None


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
