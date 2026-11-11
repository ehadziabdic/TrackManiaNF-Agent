"""Diagnose a saved IQN checkpoint: NaN, saturation, action spread."""

import sys

import torch

from config_files import config_copy
from trackmania_rl.agents import iqn


def load_net(path):
    net, _ = iqn.make_untrained_iqn_network(jit=False, is_inference=True)
    obj = torch.load(path, map_location="cuda", weights_only=False)
    if isinstance(obj, dict) and all(isinstance(v, torch.Tensor) for v in obj.values()):
        net.load_state_dict(obj)
        kind = "state_dict"
    else:
        net = obj
        kind = "module"
    net.eval()
    return net, kind


def inspect(path):
    print(f"\n==== {path} ====")
    net, kind = load_net(path)
    print("loaded as", kind)

    bad = []
    total = 0
    for name, p in net.state_dict().items():
        total += p.numel()
        if not torch.isfinite(p).all():
            bad.append(name)
    print(f"params {total:,}, non-finite tensors: {len(bad)}", bad[:5])

    for name in ("A_head.2.weight", "A_head.2.bias", "V_head.2.weight", "V_head.2.bias"):
        p = dict(net.named_parameters()).get(name)
        if p is not None:
            print(f"  {name}: absmax {p.abs().max().item():.3e}  absmean {p.abs().mean().item():.3e}")

    img = torch.zeros(1, 1, config_copy.H_downsized, config_copy.W_downsized, device="cuda")
    fl = torch.zeros(1, config_copy.float_input_dim, device="cuda")
    with torch.no_grad():
        Q, tau = net(img, fl, 32)
    print("Q shape", tuple(Q.shape), "Q finite", bool(torch.isfinite(Q).all()))
    q = Q.reshape(32, -1)
    action_means = q.mean(dim=0)
    print("per-action mean Q:", [round(v, 4) for v in action_means.tolist()])
    print("spread max-min:", round((action_means.max() - action_means.min()).item(), 5))
    print("argmax action index:", int(action_means.argmax()))
    print("action names:", list(config_copy.inputs.keys()) if isinstance(config_copy.inputs, dict) else config_copy.inputs)
    print("a zero input picks:", int(action_means.argmax()), "->", list(config_copy.inputs.keys())[int(action_means.argmax())] if isinstance(config_copy.inputs, dict) else "?")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        inspect(p)
