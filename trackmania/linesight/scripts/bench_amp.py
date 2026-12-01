"""Benchmark IQN training step: AMP vs fp32, and check AMP overflow behaviour."""

import time

import torch

from config_files import config_copy
from trackmania_rl.agents import iqn

torch.backends.cudnn.benchmark = True
device = "cuda"
batch = 512
iqn_n = config_copy.iqn_n

net, _ = iqn.make_untrained_iqn_network(jit=False, is_inference=False)
net.train()

img = torch.rand(batch, 1, config_copy.H_downsized, config_copy.W_downsized, device=device)
fl = torch.randn(batch, config_copy.float_input_dim, device=device)


def step(amp, scale=None):
    net.zero_grad(set_to_none=True)
    ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16) if amp else torch.autocast(device_type="cuda", enabled=False)
    with ctx:
        q, _ = net(img, fl, iqn_n)
        loss = q.float().abs().sum()
    if scale is not None:
        loss = loss * scale
    loss.backward()
    bad = 0
    gmax = 0.0
    for p in net.parameters():
        if p.grad is not None:
            if not torch.isfinite(p.grad).all():
                bad += 1
            else:
                gmax = max(gmax, p.grad.abs().max().item())
    return loss.item(), bad, gmax


# warmup
for _ in range(3):
    step(True, 1.0)
    step(False, 1.0)
torch.cuda.synchronize()

for label, amp in (("amp fp16", True), ("fp32", False)):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n = 10
    for _ in range(n):
        loss, bad, gmax = step(amp, 1.0)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / n
    print(f"{label:9s}: {dt*1000:7.1f} ms per fwd+bwd   loss={loss:.3e}  nonfinite_grad_tensors={bad}  max_abs_grad={gmax:.3e}")

print("\nAMP scale sensitivity (same tensors):")
for s in (65536.0, 1024.0, 16.0, 1.0, 1e-4, 7.45e-9):
    loss, bad, gmax = step(True, s)
    print(f"  scale {s:.3e}: nonfinite grad tensors {bad}, max |grad| {gmax:.3e}")
