"""
Various neural network & scheduling utilities.
"""

import math
import shutil
from pathlib import Path
from typing import List, Tuple

import random
import joblib
import numpy as np
import torch
from prettytable import PrettyTable

from trackmania_rl import run_to_video


def init_kaiming(layer, neg_slope=0, nonlinearity="leaky_relu"):
    torch.nn.init.kaiming_normal_(layer.weight, a=neg_slope, mode="fan_out", nonlinearity=nonlinearity)
    torch.nn.init.zeros_(layer.bias)


def init_xavier(layer, gain=1.0):
    torch.nn.init.xavier_normal_(layer.weight, gain=gain)
    torch.nn.init.zeros_(layer.bias)


def init_orthogonal(layer, gain=1.0):
    torch.nn.init.orthogonal_(layer.weight, gain=gain)
    torch.nn.init.zeros_(layer.bias)


def init_uniform(layer, a, b):
    torch.nn.init.uniform_(layer.weight, a=a, b=b)
    torch.nn.init.zeros_(layer.bias)


def init_normal(layer, mean, std):
    torch.nn.init.normal_(layer.weight, mean=mean, std=std)
    torch.nn.init.zeros_(layer.bias)


def log_gradient_norms(model, layer_grad_norm_history):
    l2_norms = []
    linf_norms = []
    param_names = []
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad = param.grad.detach()
            l2_norms.append(torch.norm(grad))
            linf_norms.append(torch.max(grad))
            param_names.append(name)

    l2_norms_cpu = torch.stack(l2_norms).cpu().numpy()
    linf_norms_cpu = torch.stack(linf_norms).cpu().numpy()

    for name, l2_norm, linf_norm in zip(param_names, l2_norms_cpu, linf_norms_cpu):
        layer_grad_norm_history[f"L2_grad_norm_{name}"].append(l2_norm)
        layer_grad_norm_history[f"Linf_grad_norm_{name}"].append(linf_norm)


def linear_combination(a, b, alpha):
    assert a.shape == b.shape
    a.mul_(1 - alpha)
    a.add_(alpha * b)
    return a


# From https://github.com/pfnet/pfrl/blob/2ad3d51a7a971f3fe7f2711f024be11642990d61/pfrl/utils/copy_param.py#L37
def soft_copy_param(target_link, source_link, tau):
    """Soft-copy parameters of a link to another link."""
    target_dict = target_link.state_dict()
    source_dict = source_link.state_dict()
    for k, target_value in target_dict.items():
        source_value = source_dict[k]
        if source_value.dtype in [torch.float32, torch.float64, torch.float16]:
            linear_combination(target_value, source_value, tau)
        else:
            # Scalar type
            # Some modules such as BN has scalar value `num_batches_tracked`
            target_dict[k] = source_value
            assert False, "Soft scalar update should not happen"


def custom_weight_decay(target_link, decay_factor):
    target_dict = target_link.state_dict()
    for k, target_value in target_dict.items():
        target_value.mul_(decay_factor)


def from_exponential_schedule(schedule: List[Tuple[int, float]], current_step: int):
    """
    Calculate the current scheduled value, with exponential interpolation between fixed setpoints at given steps.
    If current step is larger than the largest scheduled step, return the value prescribed by the largest scheduled step.

    Args:
        - schedule:         a list of (step, value) tuples. Must contain a value for step 0.
        - current_step:     an int representing... the current step

    Returns:
        value: the value defined by the schedule and current_step
    """
    schedule = sorted(schedule, key=lambda p: p[0])  # Sort by step in case it was not defined in sorted order
    assert schedule[0][0] == 0
    schedule_end_index = next((idx for idx, p in enumerate(schedule) if p[0] > current_step), -1)  # Returns -1 if none is found
    if schedule_end_index == -1:
        return schedule[-1][1]
    else:
        assert schedule_end_index >= 1
        schedule_end_step = schedule[schedule_end_index][0]
        schedule_begin_step = schedule[schedule_end_index - 1][0]
        annealing_period = schedule_end_step - schedule_begin_step
        end_value = schedule[schedule_end_index][1]
        begin_value = schedule[schedule_end_index - 1][1]
        ratio = begin_value / end_value
        assert annealing_period > 0
        return begin_value * math.exp(-math.log(ratio) * (current_step - schedule_begin_step) / annealing_period)


def from_linear_schedule(schedule, current_step):
    """
    Calculate the current scheduled value, with linear interpolation between fixed setpoints at given steps.
    If current step is larger than the largest scheduled step, return the value prescribed by the largest scheduled step.

    Args:
        - schedule:         a list of (step, value) tuples. Must contain a value for step 0.
        - current_step:     an int representing... the current step

    Returns:
        value: the value defined by the schedule and current_step
    """
    schedule = sorted(schedule, key=lambda p: p[0])  # Sort by step in case it was not defined in sorted order
    assert schedule[0][0] == 0
    return np.interp([current_step], [p[0] for p in schedule], [p[1] for p in schedule])[0]


def from_staircase_schedule(schedule, current_step):
    """
    Calculate the current scheduled value, with no interpolation between steps.

    Args:
        - schedule:         a list of (step, value) tuples. Must contain a value for step 0.
        - current_step:     an int representing... the current step

    Returns:
        value: the value defined by the schedule and current_step
    """
    schedule = sorted(schedule, key=lambda p: p[0])  # Sort by step in case it was not defined in sorted order
    assert schedule[0][0] == 0
    return next((p for p in reversed(schedule) if p[0] <= current_step))[1]


def count_parameters(model):
    # from https://stackoverflow.com/questions/49201236/check-the-total-number-of-parameters-in-a-pytorch-model
    table = PrettyTable(["Modules", "Parameters"])
    total_params = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        params = parameter.numel()
        table.add_row([name, params])
        total_params += params
    print(table)
    print(f"Total Trainable Params: {total_params}")
    return total_params


def save_run(
    base_dir: Path,
    run_dir: Path,
    rollout_results: dict,
    inputs_filename: str,
    inputs_only: bool,
):
    run_dir.mkdir(parents=True, exist_ok=True)
    run_to_video.write_actions_in_tmi_format(rollout_results["actions"], run_dir / inputs_filename)
    if not inputs_only:
        shutil.copy(base_dir / "config_files" / "config_copy.py", run_dir / "config.bak.py")
        joblib.dump(rollout_results["q_values"], run_dir / "q_values.joblib")


def save_checkpoint(
    checkpoint_dir: Path,
    online_network: torch.nn.Module,
    target_network: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
):
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(online_network.state_dict(), checkpoint_dir / "weights1.torch")
    torch.save(target_network.state_dict(), checkpoint_dir / "weights2.torch")
    torch.save(optimizer.state_dict(), checkpoint_dir / "optimizer1.torch")
    torch.save(scaler.state_dict(), checkpoint_dir / "scaler.torch")

def set_random_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def outside_racing_corridor(
    position_x: float,
    line_x: float,
    center_x: float,
    half_width: float,
    follows_line: bool = False,
    right_margin: float = None,
) -> bool:
    """True when the car has left the road corridor of the final sector.

    Why: the corridor used to be a fixed box around x = 370, so 356 to 384. The
    ext5 racing line peaks at x 381.3 in the boost section, only 2.7 m from
    that edge, and the good policy already drives at 382.1. A tracking error of
    a few metres, which the reward barely prices, therefore turned into a dead
    rollout with a -6.0 penalty and no finish bonus, and both collapses of
    2026-11-11 and 2026-11-12 ended in that band.

    Args:
        position_x: the lateral coordinate of the car.
        line_x: the lateral coordinate of the racing line at this zone.
        center_x: the centre of the fixed corridor.
        half_width: the half width of the fixed corridor.
        follows_line: when True the right edge follows the racing line.
        right_margin: the margin kept to the right of the line. Defaults to
            half_width.

    Returns:
        True when the car is outside the corridor.
    """
    if not follows_line:
        return abs(position_x - center_x) > half_width
    left_x = center_x - half_width
    margin = half_width if right_margin is None else right_margin
    right_x = line_x + margin
    return position_x < left_x or position_x > right_x


BRAKE_ACTION_INDICES = frozenset({6, 7, 8, 9, 10, 11})


def brake_duty_in_zone_window(actions, zones, lo: int, hi: int) -> float:
    """The share of the frames inside a zone window that hold the brake.

    Why: the collapse of 2026-11-11 and 2026-11-12 both started with the
    learner removing the braking in the descent (zones 5050-5450): the brake
    duty fell from about 38 percent to 15 percent and then to 6.5 percent, the
    car flew the descent and landed 5 to 15 m to the right of the line, and
    the rollouts died in the boost section. That is the earliest observable
    sign of the chain, so it is worth one number per rollout.

    Args:
        actions: the action indices of the rollout.
        zones: the zone index of each frame.
        lo: the first zone of the window.
        hi: the last zone of the window, inclusive.

    Returns:
        A number between 0 and 1, or 0.0 when the rollout never entered the
        window.
    """
    inside = 0
    braking = 0
    for action, zone in zip(actions, zones):
        if lo <= int(zone) <= hi:
            inside += 1
            if int(action) in BRAKE_ACTION_INDICES:
                braking += 1
    if inside == 0:
        return 0.0
    return braking / inside


def is_new_alltime_best(rollout_results: dict, end_race_stats: dict, alltime_min_ms: dict, map_name: str) -> bool:
    """True when this rollout sets a new all-time best lap for the map.

    Why: a cutoff reports the cutoff duration as its race time, so a rollout
    that ran into the 120 second wall used to be saved as if it were a 120
    second lap. It went into the alltime_min_ms counter and into the best_runs
    folder. Only a rollout that actually crossed the line may set the record,
    and only a lap that started on the line is comparable with a lap time.

    Args:
        rollout_results: the rollout, which says whether it started on the line.
        end_race_stats: the stats of the rollout, with race_finished and race_time.
        alltime_min_ms: the current record per map.
        map_name: the map of this rollout.

    Returns:
        True when the rollout is a new all-time best lap.
    """
    if not rollout_results.get("started_from_line", True):
        return False
    if not end_race_stats.get("race_finished", False):
        return False
    return end_race_stats["race_time"] < alltime_min_ms.get(map_name, 99999999999)


class PolicyHeadFreeze:
    """Keeps the advantage head out of the optimizer for a number of batches.

    Why: after Phase A changed the value target (the finish zone moved and the
    action attribution was fixed), the first batches of training moved the
    policy far enough to break it. Arming this freeze lets the value head
    adapt to the new target first, with the advantage head held still.

    It is a partial freeze. The shared trunk still receives the gradient of the
    value loss, so the policy can still move indirectly. It is therefore off by
    default and only armed when a canary shows the policy moving too fast.

    Args:
        head_prefix: parameter name prefix of the advantage head.
    """

    def __init__(self, head_prefix: str = "A_head"):
        self.head_prefix = head_prefix
        self.batches_left = 0

    def arm(self, n_batches: int) -> None:
        """Freeze the advantage head for the next n_batches batches."""
        self.batches_left = max(0, int(n_batches))

    def apply(self, named_parameters) -> int:
        """Drop the advantage head gradients if the freeze is active.

        Args:
            named_parameters: iterable of (name, parameter) pairs.

        Returns:
            The number of gradients that were dropped.
        """
        if self.batches_left <= 0:
            return 0
        self.batches_left -= 1
        dropped = 0
        for name, param in named_parameters:
            if name.startswith(self.head_prefix) and param.grad is not None:
                param.grad = None
                dropped += 1
        return dropped


def gradient_diagnostics(
    named_grads,
    clip_grad_norm: float,
    clip_grad_value: float,
    head_prefixes: Tuple[str, ...] = ("A_head", "V_head"),
) -> dict:
    """Summarise the raw gradients of one batch, before any clipping is applied.

    Why: the learner used to log the gradient norm and nothing else, so a
    collapse could not be told apart from a plateau. These numbers say what the
    clipping did to the update:
      grad_norm_total                 L2 norm over every coordinate
      grad_norm_<head>                L2 norm of the coordinates of that head
      grad_norm_other                 everything that is not in a named head
      grad_norm_clip_scale            factor the norm clip would apply (1 = untouched)
      grad_value_clip_hit_fraction    share of coordinates at or above the value clip

    Args:
        named_grads: iterable of (name, grad) pairs. None gradients are skipped.
        clip_grad_norm: the norm clip that will be applied after this call.
        clip_grad_value: the per-coordinate clip that will be applied after this call.
        head_prefixes: parameter name prefixes that get their own norm.

    Returns:
        A dict of plain floats.
    """
    per_param = []
    for name, grad in named_grads:
        if grad is None:
            continue
        g = grad.detach()
        squared = (g * g).sum().reshape(1)
        if clip_grad_value is not None and clip_grad_value > 0:
            hits = (g.abs() >= clip_grad_value).sum().reshape(1)
        else:
            hits = torch.zeros(1, dtype=torch.long, device=g.device)
        key = "other"
        for head in head_prefixes:
            if name.startswith(head):
                key = head
                break
        per_param.append((key, squared, hits, g.numel()))

    empty = {"grad_norm_total": 0.0, "grad_norm_clip_scale": 1.0, "grad_value_clip_hit_fraction": 0.0}
    for head in head_prefixes:
        empty[f"grad_norm_{head}"] = 0.0
    empty["grad_norm_other"] = 0.0
    if not per_param:
        return empty

    # One device transfer for the whole batch, not one per parameter.
    squared = torch.cat([item[1] for item in per_param]).double().cpu().tolist()
    hits = torch.cat([item[2] for item in per_param]).double().cpu().tolist()

    total_squared = 0.0
    head_squared = {head: 0.0 for head in head_prefixes}
    other_squared = 0.0
    coordinates = 0
    hit_coordinates = 0.0
    for (key, _, _, numel), square, hit in zip(per_param, squared, hits):
        total_squared += square
        if key == "other":
            other_squared += square
        else:
            head_squared[key] += square
        coordinates += numel
        hit_coordinates += hit

    total = total_squared**0.5
    diagnostics = {
        "grad_norm_total": total,
        "grad_norm_clip_scale": 1.0 if total <= clip_grad_norm else clip_grad_norm / total,
        "grad_value_clip_hit_fraction": (hit_coordinates / coordinates) if coordinates else 0.0,
    }
    for head in head_prefixes:
        diagnostics[f"grad_norm_{head}"] = head_squared[head] ** 0.5
    diagnostics["grad_norm_other"] = other_squared**0.5
    return diagnostics
