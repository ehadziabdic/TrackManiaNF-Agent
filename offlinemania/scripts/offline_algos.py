"""
Self-contained offline RL algorithms in pure PyTorch (no d3rlpy, no gym env).

This module is the guaranteed fallback training path for the `offlinemania-rl`
environment.  It consumes plain numpy arrays that were loaded from the
OfflineMania HDF5 datasets, so it never imports `mlagents_envs` and never
needs the Unity game.

Implemented:
  * `BCConfig`   - behaviour cloning (MLP regressor or Gaussian policy)
  * `IQLConfig`  - implicit Q-learning (expectile value function)
  * `CQLConfig`  - conservative Q-learning (continuous-action SAC backbone, CQL(H) form)

Known fidelity limits of this reference implementation (2026-11-12 review):
  * IQL here uses a discount `gamma` and NO target networks; d3rlpy's IQL and the
    paper use a Polyak target Q (tau = 0.005). Prefer d3rlpy for the real P2 runs;
    this module exists so the pipeline is verifiable even without it.
  * CQL here is fixed-weight CQL(H): logsumexp over OOD actions from the current
    policy plus uniform actions, minus Q at dataset actions, no Lagrangian
    auto-tuning of alpha.
  * Deployment contract: actions are clipped to the declared Box(-1, 1) inside
    act() at evaluation time, never inside the model itself.

All algorithms share the same `Transition` container so they can be swapped
without touching the data loader.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Data container
# --------------------------------------------------------------------------- #
@dataclass
class Transition:
    """A batch of transitions stored as numpy arrays."""

    observations: np.ndarray  # (N, obs_dim)
    actions: np.ndarray  # (N, act_dim)
    rewards: np.ndarray  # (N,) or (N, 1)
    next_observations: np.ndarray  # (N, obs_dim)
    terminals: np.ndarray  # (N,) or (N, 1) - 1.0 == true terminal
    timeouts: np.ndarray  # (N,) or (N, 1) - 1.0 == time limit

    def __post_init__(self) -> None:
        self.observations = np.asarray(self.observations, dtype=np.float32)
        self.actions = np.asarray(self.actions, dtype=np.float32)
        self.rewards = np.asarray(self.rewards, dtype=np.float32).reshape(-1)
        self.next_observations = np.asarray(self.next_observations, dtype=np.float32)
        self.terminals = np.asarray(self.terminals, dtype=np.float32).reshape(-1)
        self.timeouts = np.asarray(self.timeouts, dtype=np.float32).reshape(-1)
        if self.actions.ndim == 1:
            self.actions = self.actions[:, None]

    @property
    def size(self) -> int:
        return int(self.observations.shape[0])

    @property
    def obs_dim(self) -> int:
        return int(self.observations.shape[1])

    @property
    def act_dim(self) -> int:
        return int(self.actions.shape[1])

    def to_torch(self, device: torch.device) -> Tuple[torch.Tensor, ...]:
        return (
            torch.as_tensor(self.observations, device=device),
            torch.as_tensor(self.actions, device=device),
            torch.as_tensor(self.rewards, device=device),
            torch.as_tensor(self.next_observations, device=device),
            torch.as_tensor(self.terminals, device=device),
        )


def sample_indices(n: int, batch_size: int, rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, n, size=min(batch_size, n))


# --------------------------------------------------------------------------- #
# Networks
# --------------------------------------------------------------------------- #
def mlp(sizes, activation=nn.ReLU, output_activation=None) -> nn.Sequential:
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(activation())
    if output_activation is not None:
        layers.append(output_activation())
    return nn.Sequential(*layers)


class GaussianPolicy(nn.Module):
    """Tanh-squashed-free Gaussian policy.

    The OfflineMania action space is declared as Box(-1, 1) by the Unity
    wrapper, but the recorded dataset contains actions outside that range
    (up to ~4.5 for the expert data), so training targets are the raw dataset
    actions and the policy head stays unbounded. Deployment contract: actions
    are clipped to [-1, 1] inside act() at evaluation time, never inside the
    model.
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden: Tuple[int, ...] = (256, 256)):
        super().__init__()
        self.net = mlp([obs_dim, *hidden, act_dim * 2])
        self.act_dim = act_dim

    def forward(self, obs: torch.Tensor):
        mu, log_std = self.net(obs).chunk(2, dim=-1)
        log_std = torch.clamp(log_std, -20.0, 2.0)
        return mu, log_std

    def sample(self, obs: torch.Tensor, deterministic: bool = False):
        mu, log_std = self.forward(obs)
        if deterministic:
            return mu, None, None
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        action = dist.rsample()
        log_prob = dist.log_prob(action).sum(-1)
        return action, log_prob, torch.distributions.Normal(mu, std).entropy().sum(-1)

    def log_prob(self, obs: torch.Tensor, action: torch.Tensor):
        mu, log_std = self.forward(obs)
        dist = torch.distributions.Normal(mu, log_std.exp())
        return dist.log_prob(action).sum(-1)


class TwinQ(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: Tuple[int, ...] = (256, 256)):
        super().__init__()
        self.q1 = mlp([obs_dim + act_dim, *hidden, 1])
        self.q2 = mlp([obs_dim + act_dim, *hidden, 1])

    def forward(self, obs: torch.Tensor, action: torch.Tensor):
        x = torch.cat([obs, action], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


# --------------------------------------------------------------------------- #
# Algorithms
# --------------------------------------------------------------------------- #
@dataclass
class BCConfig:
    """Behaviour cloning: regression of the dataset action on the observation."""

    hidden_sizes: Tuple[int, ...] = (256, 256)
    batch_size: int = 256
    lr: float = 1.0e-3
    steps: int = 1000
    seed: int = 0


class BC:
    """Deterministic behaviour cloning (MSE)."""

    def __init__(self, config: BCConfig, device: torch.device):
        self.config = config
        self.device = device
        self.rng = np.random.default_rng(config.seed)
        torch.manual_seed(config.seed)
        self.policy = None

    def _build(self, obs_dim: int, act_dim: int) -> nn.Module:
        return mlp([obs_dim, *self.config.hidden_sizes, act_dim]).to(self.device)

    def fit(self, data: Transition, n_steps: Optional[int] = None) -> dict:
        n_steps = n_steps or self.config.steps
        self.policy = self._build(data.obs_dim, data.act_dim)
        opt = torch.optim.Adam(self.policy.parameters(), lr=self.config.lr)
        obs = torch.as_tensor(data.observations, device=self.device)
        act = torch.as_tensor(data.actions, device=self.device)
        losses = []
        for _ in range(n_steps):
            idx = torch.as_tensor(sample_indices(data.size, self.config.batch_size, self.rng), device=self.device)
            pred = self.policy(obs[idx])
            loss = F.mse_loss(pred, act[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        return {
            "final_loss": losses[-1],
            "mean_loss": float(np.mean(losses)),
            "steps": n_steps,
            "loss_history": losses,
        }

    @torch.no_grad()
    def predict(self, observations: np.ndarray) -> np.ndarray:
        obs = torch.as_tensor(np.asarray(observations, dtype=np.float32), device=self.device)
        return self.policy(obs).cpu().numpy()


@dataclass
class IQLConfig:
    """Implicit Q-learning (Kostrikov et al., 2021) for continuous control."""

    hidden_sizes: Tuple[int, ...] = (256, 256)
    batch_size: int = 256
    lr: float = 1.0e-3
    expectile: float = 0.7
    # inverse temperature for the advantage-weighted regression (d3rlpy weight_temp)
    weight_temp: float = 3.0
    # discount factor of the TD backup (IQL Q-target is r + gamma * V(s'))
    gamma: float = 0.99
    steps: int = 1000
    seed: int = 0


class IQL:
    """IQL: expectile value function + Q + advantage-weighted policy."""

    def __init__(self, config: IQLConfig, device: torch.device):
        self.config = config
        self.device = device
        self.rng = np.random.default_rng(config.seed)
        torch.manual_seed(config.seed)
        self.value = None
        self.q = None
        self.policy = None

    def fit(self, data: Transition, n_steps: Optional[int] = None) -> dict:
        n_steps = n_steps or self.config.steps
        obs_dim, act_dim = data.obs_dim, data.act_dim
        h = self.config.hidden_sizes
        self.value = mlp([obs_dim, *h, 1]).to(self.device)
        self.q = TwinQ(obs_dim, act_dim, h).to(self.device)
        self.policy = GaussianPolicy(obs_dim, act_dim, h).to(self.device)

        opt_v = torch.optim.Adam(self.value.parameters(), lr=self.config.lr)
        opt_q = torch.optim.Adam(self.q.parameters(), lr=self.config.lr)
        opt_p = torch.optim.Adam(self.policy.parameters(), lr=self.config.lr)

        o, a, r, no, term = data.to_torch(self.device)
        losses = {"v": [], "q": [], "p": []}
        for _ in range(n_steps):
            idx = torch.as_tensor(sample_indices(data.size, self.config.batch_size, self.rng), device=self.device)
            o_b, a_b, r_b, no_b, term_b = o[idx], a[idx], r[idx], no[idx], term[idx]

            # 1. value function: expectile regression on min(Q1, Q2)
            with torch.no_grad():
                q1, q2 = self.q(o_b, a_b)
                min_q = torch.min(q1, q2)
            v = self.value(o_b).squeeze(-1)
            diff = min_q - v
            weight = torch.where(diff > 0, self.config.expectile, 1.0 - self.config.expectile)
            v_loss = (weight * diff.pow(2)).mean()
            opt_v.zero_grad()
            v_loss.backward()
            opt_v.step()

            # 2. Q function: TD regression towards V(s') with a discount
            with torch.no_grad():
                next_v = self.value(no_b).squeeze(-1)
                target = r_b + self.config.gamma * (1.0 - term_b) * next_v
            q1, q2 = self.q(o_b, a_b)
            q_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
            opt_q.zero_grad()
            q_loss.backward()
            opt_q.step()

            # 3. policy: advantage-weighted regression
            with torch.no_grad():
                q1, q2 = self.q(o_b, a_b)
                adv = torch.min(q1, q2) - self.value(o_b).squeeze(-1)
                weight = torch.clamp(torch.exp(adv / self.config.weight_temp), max=100.0)
            log_prob = self.policy.log_prob(o_b, a_b)
            p_loss = -(weight * log_prob).mean()
            opt_p.zero_grad()
            p_loss.backward()
            opt_p.step()

            losses["v"].append(float(v_loss.item()))
            losses["q"].append(float(q_loss.item()))
            losses["p"].append(float(p_loss.item()))
        result = {f"{k}_loss": float(np.mean(v[-50:])) for k, v in losses.items()} | {"steps": n_steps}
        result.update({f"{k}_loss_history": v for k, v in losses.items()})
        return result

    @torch.no_grad()
    def predict(self, observations: np.ndarray) -> np.ndarray:
        obs = torch.as_tensor(np.asarray(observations, dtype=np.float32), device=self.device)
        action, _, _ = self.policy.sample(obs, deterministic=True)
        return action.cpu().numpy()


@dataclass
class CQLConfig:
    """Conservative Q-learning (Kumar et al., 2020), continuous-action CQL(H).

    Fixed-weight conservative penalty (no Lagrangian auto-tuning): the critic is
    penalised by alpha * (logsumexp_a' Q(s, a') - Q(s, a_data)), where a' are
    OOD actions sampled from the current policy and uniformly at random.
    """

    hidden_sizes: Tuple[int, ...] = (256, 256)
    batch_size: int = 256
    lr: float = 1.0e-3
    alpha: float = 5.0  # fixed conservative weight (Kumar CQL(H); d3rlpy conservative_weight default is 5.0)
    sac_temperature: float = 0.2  # entropy temperature of the SAC backbone, independent of alpha
    gamma: float = 0.99
    n_action_samples: int = 10  # OOD actions per state per critic (policy + uniform)
    steps: int = 1000
    seed: int = 0


class CQL:
    """CQL(H) on top of a SAC-style twin-Q backbone (fixed alpha, no Lagrange tuning)."""

    def __init__(self, config: CQLConfig, device: torch.device):
        self.config = config
        self.device = device
        self.rng = np.random.default_rng(config.seed)
        torch.manual_seed(config.seed)
        self.q = None
        self.policy = None

    def fit(self, data: Transition, n_steps: Optional[int] = None) -> dict:
        n_steps = n_steps or self.config.steps
        obs_dim, act_dim = data.obs_dim, data.act_dim
        h = self.config.hidden_sizes
        self.q = TwinQ(obs_dim, act_dim, h).to(self.device)
        self.policy = GaussianPolicy(obs_dim, act_dim, h).to(self.device)
        opt_q = torch.optim.Adam(self.q.parameters(), lr=self.config.lr)
        opt_p = torch.optim.Adam(self.policy.parameters(), lr=self.config.lr)

        o, a, r, no, term = data.to_torch(self.device)
        losses = {"q": [], "cql": [], "p": []}
        for _ in range(n_steps):
            idx = torch.as_tensor(sample_indices(data.size, self.config.batch_size, self.rng), device=self.device)
            o_b, a_b, r_b, no_b, term_b = o[idx], a[idx], r[idx], no[idx], term[idx]

            with torch.no_grad():
                next_action, next_log_prob, _ = self.policy.sample(no_b)
                nq1, nq2 = self.q(no_b, next_action)
                next_min_q = torch.min(nq1, nq2) - self.config.sac_temperature * next_log_prob
                target = r_b + self.config.gamma * (1.0 - term_b) * next_min_q

            q1, q2 = self.q(o_b, a_b)
            q_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)

            # conservative penalty, CQL(H): logsumexp over OOD actions minus Q(dataset action).
            # OOD samples come from the current policy and from a uniform draw in the declared
            # Box(-1, 1) action range. Sign is "- Q(data)": the critic is pushed UP on data
            # actions and DOWN on everything else.
            ood_actions = [self.policy.sample(o_b)[0] for _ in range(self.config.n_action_samples)]
            ood_actions += [torch.rand_like(a_b) * 2.0 - 1.0 for _ in range(self.config.n_action_samples)]
            qs1, qs2 = [], []
            for act in ood_actions:
                q_ood1, q_ood2 = self.q(o_b, act)
                qs1.append(q_ood1)
                qs2.append(q_ood2)
            ood_logsumexp_q1 = torch.logsumexp(torch.stack(qs1, dim=1), dim=1)
            ood_logsumexp_q2 = torch.logsumexp(torch.stack(qs2, dim=1), dim=1)
            cql_loss = 0.5 * self.config.alpha * (
                (ood_logsumexp_q1 - q1).mean() + (ood_logsumexp_q2 - q2).mean()
            )
            total_q = q_loss + cql_loss
            opt_q.zero_grad()
            total_q.backward()
            opt_q.step()

            # policy: SAC actor loss with its own temperature
            new_action, log_prob, _ = self.policy.sample(o_b)
            nq1, nq2 = self.q(o_b, new_action)
            p_loss = (self.config.sac_temperature * log_prob - torch.min(nq1, nq2)).mean()
            opt_p.zero_grad()
            p_loss.backward()
            opt_p.step()

            losses["q"].append(float(q_loss.item()))
            losses["cql"].append(float(cql_loss.item()))
            losses["p"].append(float(p_loss.item()))
        result = {f"{k}_loss": float(np.mean(v[-50:])) for k, v in losses.items()} | {"steps": n_steps}
        result.update({f"{k}_loss_history": v for k, v in losses.items()})
        return result

    @torch.no_grad()
    def predict(self, observations: np.ndarray) -> np.ndarray:
        obs = torch.as_tensor(np.asarray(observations, dtype=np.float32), device=self.device)
        action, _, _ = self.policy.sample(obs, deterministic=True)
        return action.cpu().numpy()


ALGOS = {"bc": BC, "iql": IQL, "cql": CQL}
